import time
import threading
import numpy as np
import whisper
import sounddevice as sd
from scipy.io.wavfile import write, read
from queue import Queue
from rich.console import Console
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain
from langchain.prompts import PromptTemplate
from langchain_community.llms import Ollama
from TTS.api import TTS
import torch

# Setup console
console = Console()

# Load Whisper model for speech-to-text
stt = whisper.load_model("base.en")

# Load XTTS model for text-to-speech with voice cloning
tts_model = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=torch.cuda.is_available())

# Setup Ollama conversation chain
template = """You are a helpful and friendly AI assistant. You are polite, respectful, and aim to provide concise responses of less than 20 words.
The conversation transcript is as follows:
{history}
And here is the user's follow-up: {input}
Your response:"""
PROMPT = PromptTemplate(input_variables=["history", "input"], template=template)
chain = ConversationChain(
    prompt=PROMPT,
    verbose=False,
    memory=ConversationBufferMemory(ai_prefix="Assistant:"),
    llm=Ollama(model="llama3"),  # Change to your preferred Ollama model
)

# Function to record audio
def record_audio(duration=5, samplerate=16000):
    console.print(f"Recording for {duration} seconds...")
    audio = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype='int16')
    sd.wait()
    console.print("Recording finished.")
    return audio.flatten(), samplerate

# Function to transcribe audio to text
def transcribe(audio_data, samplerate):
    # Save temporary audio file for Whisper
    temp_file = "temp.wav"
    write(temp_file, samplerate, audio_data)
    result = stt.transcribe(temp_file)
    return result["text"].strip()

# Function to get LLM response
def get_llm_response(input_text):
    return chain.run(input_text)

# Function to synthesize speech with cloned voice
def synthesize(text, speaker_wav="sample.wav", output_file="output.wav"):
    tts_model.tts_to_file(text=text, speaker_wav=speaker_wav, language="en", file_path=output_file)

# Function to play audio
def play_audio(file_path):
    samplerate, audio = read(file_path)
    sd.play(audio, samplerate)
    sd.wait()

# Main function
def main():
    # Step 1: Record voice sample for cloning
    console.print("First, record a voice sample (speak clearly for 5-10 seconds).")
    input("Press Enter to start recording...")
    audio_sample, sr = record_audio(duration=10)  # 10 seconds sample
    write("sample.wav", sr, audio_sample)
    console.print("Voice sample saved as 'sample.wav'.")

    # Step 2: Conversation loop
    while True:
        console.print("\nPress Enter to start talking (or type 'exit' to quit)...")
        user_input = input()
        if user_input.lower() == 'exit':
            break

        # Record user query
        audio_data, samplerate = record_audio(duration=5)  # Adjust duration as needed

        # Transcribe
        transcribed_text = transcribe(audio_data, samplerate)
        if not transcribed_text:
            console.print("No speech detected. Try again.")
            continue
        console.print(f"You said: {transcribed_text}")

        # Get LLM response
        response = get_llm_response(transcribed_text)
        console.print(f"Assistant: {response}")

        # Synthesize and play response in cloned voice
        synthesize(response, speaker_wav="sample.wav")
        play_audio("output.wav")

if __name__ == "__main__":
    main()
