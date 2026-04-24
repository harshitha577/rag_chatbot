"""Convert recorded audio bytes to text via OpenAI Whisper API."""
from __future__ import annotations

import io

from openai import OpenAI

from src.config.settings import settings


def transcribe(audio_bytes: bytes, filename: str = "audio.wav") -> str | None:
    """Send audio bytes to Whisper and return the transcript, or None on failure."""
    if not audio_bytes:
        return None
    try:
        client = OpenAI(api_key=settings.openai_api_key)
        audio_file = io.BytesIO(audio_bytes)
        audio_file.name = filename  # Whisper needs a filename with an extension
        transcript = client.audio.transcriptions.create(
            model=settings.whisper_model,
            file=audio_file,
        )
        return transcript.text.strip() or None
    except Exception as exc:  # noqa: BLE001
        print(f"[voice] Whisper error: {exc}")
        return None
