import subprocess
import json
import google.generativeai as genai
import api_key
import os
import re

from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector
import whisper

try:
    genai.configure(api_key=api_key.API_KEY)
except AttributeError:
    print("Error: API_KEY not found")
    exit()

def get_video_info(video_path):
    print("Analyzing technical details...")
    command = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", video_path
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode == 0:
        return json.loads(result.stdout)
    print("Error: Could not get video info.")
    return None

def find_scenes(video_path):
    print("Detecting scene changes")
    try:
        video = open_video(video_path)
        scene_manager = SceneManager()
        scene_manager.add_detector(ContentDetector())
        scene_manager.detect_scenes(video, show_progress=False)
        scene_list = scene_manager.get_scene_list()
        return [(s[0].get_timecode(), s[1].get_timecode()) for s in scene_list]
    except Exception as e:
        print(f"Warning: Could not process scenes: {e}")
        return []

def transcribe_audio(video_path):
    print("Transcribing audio")
    temp_audio_path = "temp_audio_for_transcription.wav"
    try:
        command = f'ffmpeg -i "{video_path}" -vn -acodec pcm_s16le -ar 16000 -ac 1 -y "{temp_audio_path}"'
        subprocess.run(command, shell=True, check=True, capture_output=True)
        
        model = whisper.load_model("tiny")
        result = model.transcribe(temp_audio_path, fp16=False)
        os.remove(temp_audio_path)
        return result['text']
    except Exception as e:
        if os.path.exists(temp_audio_path):
            os.remove(temp_audio_path)
        print(f"Warning: Could not transcribe audio: {e}")
        return "No speech detected or an error occurred."

def get_ai_suggestions(analysis_report):
    suggestion_prompt = f"""
    You are an expert, creative video editor. I have analyzed a video and here is the report:
    ---
    {analysis_report}
    ---
    Based on this report, please provide a list of 3 to 5 creative and practical editing suggestions.
    For each suggestion, briefly explain why it's a good idea based on the analysis.
    Format your response as a numbered list. Be concise and inspiring.
    """
    
    print("Brainstorming editing ideas...")
    try:
        model = genai.GenerativeModel('gemini-flash-latest')
        response = model.generate_content(suggestion_prompt)
        return response.text
    except Exception as e:
        print(f"Error getting AI suggestions: {e}")
        return "Could not generate suggestions."


def load_instructions(filepath):
    try:
        with open(filepath, 'r') as f:
            return [json.loads(line) for line in f]
    except FileNotFoundError:
        print(f"Error: Instructions file not found at '{filepath}'.")
        return None
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from '{filepath}'. Make sure it's a valid JSON Lines file.")
        return None

def generate_ffmpeg_command(prompt, instructions, video_filename):
    formatted_instructions = ""
    for i, item in enumerate(instructions):
        formatted_instructions += f"{i+1}. Instruction: \"{item['instruction']}\"\n"

    matcher_prompt = f"""
    You are a command matching system. Find the best match for the user's request from the list below.
    The user's input video is named: "{video_filename}"
    Available instructions:
    ---
    {formatted_instructions}
    ---
    User's request: "{prompt}"
    Analyze the request.
    - If you find a match, respond with ONLY the instruction number (e.g., "5").
    - If no match, respond with ONLY the text "NO_MATCH".
    """

    print("Searching for a local command match...")
    try:
        model = genai.GenerativeModel('gemini-flash-latest')
        response = model.generate_content(matcher_prompt)
        match_result = response.text.strip()

        if match_result.isdigit():
            command_index = int(match_result) - 1
            if 0 <= command_index < len(instructions):
                command_template = instructions[command_index]['output']
                command = command_template.replace("input.mp4", f'"{video_filename}"')
                print("Local match found!")
                return command
        
        print("No local match found. Asking AI to generate a new command...")
        return generate_new_command(prompt, video_filename)

    except Exception as e:
        print(f"Error during AI matching: {e}")
        return None

def generate_new_command(prompt, video_filename):
    generator_prompt = f"""
    You are an expert FFmpeg command generator. Convert the user's request into a single, executable FFmpeg command.
    - The user's input video file is named: "{video_filename}"
    - You MUST use this filename as the primary input.
    - Provide only the raw command.
    - If the user asks to add audio, use a placeholder like `music.mp3`.
    - Create a logical output filename.
    User's request: "{prompt}"
    """
    model = genai.GenerativeModel('gemini-flash-latest')
    response = model.generate_content(generator_prompt)
    return response.text.strip()

def execute_command(command):
    final_command = command
    audio_placeholders = ['music.mp3', 'newaudio.mp3', 'logo.png'] 
    found_placeholder = None
    for placeholder in audio_placeholders:
        if placeholder in command:
            found_placeholder = placeholder
            break

    if found_placeholder:
        print(f"\nThis command requires an additional file: '{found_placeholder}'")
        while True:
            extra_file_path = input(f"> Please provide the path to your {os.path.splitext(found_placeholder)[1][1:]} file: ")
            if os.path.exists(extra_file_path):
                final_command = command.replace(found_placeholder, f'"{extra_file_path}"')
                break
            else:
                print("File not found. Please provide a valid path.")

    print(f"\nFinal Command:\n   {final_command}")
    print("\nExecuting command")
    try:
        subprocess.run(final_command, shell=True, check=True)
        print("\nTask completed")
    except Exception as e:
        print(f"Error executing FFmpeg command: {e}")


def main():
    instructions = load_instructions('instructions.json')
    if instructions is None:
        return

    print("--- Creative AI Video Editor ---")
    
    video_path = ""
    while True:
        video_path = input("> Please provide the path to your video file: ")
        if os.path.exists(video_path):
            break
        else:
            print("File not found. Please provide a valid path.")

    print("\nStarting analysis...")
    
    info = get_video_info(video_path)
    if not info: return 
    
    scenes = find_scenes(video_path)
    transcript = transcribe_audio(video_path)
    
    duration = float(info['format']['duration'])
    report = f"""
    Video Analysis Report for "{os.path.basename(video_path)}":
    - Duration: {duration:.2f} seconds
    - Resolution: {info['streams'][0]['width']}x{info['streams'][0]['height']}
    - Scene Count: {len(scenes)} scenes detected.
    - Audio Transcript Summary: "{transcript[:300].strip()}..." 
    """

    suggestions = get_ai_suggestions(report)
    print("\nHere are a few ideas for your video:")
    print("------------------------------------")
    print(suggestions)
    print("------------------------------------")
    
    print("\nWhat would you like to do?")
    user_prompt = input("> You can choose a suggestion by number or type your own command: ")

    if user_prompt:
        if user_prompt.isdigit() and suggestions:
            try:
                suggestion_lines = [line.strip() for line in suggestions.split('\n') if line.strip()]
                chosen_line = next(line for line in suggestion_lines if line.startswith(f"{user_prompt}."))
                user_prompt = chosen_line.split('.', 1)[1].strip()
                print(f"Great, let's work on: '{user_prompt}'")
            except (ValueError, StopIteration):
                print("Invalid number. Treating input as a custom command.")

        ffmpeg_command = generate_ffmpeg_command(user_prompt, instructions, video_path)
        if ffmpeg_command:
            execute_command(ffmpeg_command)

if __name__ == "__main__":
    main()