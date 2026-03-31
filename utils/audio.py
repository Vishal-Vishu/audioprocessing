import os
from pydub import AudioSegment
import whisper

from config import TEMP_AUDIO_PATH, WHISPER_MODEL


# Load Whisper model once (efficient)
whisper_model = whisper.load_model(WHISPER_MODEL)


def preprocess_audio(input_path: str, output_path: str = TEMP_AUDIO_PATH) -> str:
    """
    Normalize audio:
    - Convert to mono
    - Resample to 16kHz
    - Export as WAV
    """
    audio = AudioSegment.from_file(input_path)

    audio = audio.set_channels(1)
    audio = audio.set_frame_rate(16000)

    audio.export(output_path, format="wav")

    return output_path


def transcribe_audio(file_path: str) -> str:
    """
    Transcribe audio using Whisper
    """
    result = whisper_model.transcribe(file_path)

    return result.get("text", "")