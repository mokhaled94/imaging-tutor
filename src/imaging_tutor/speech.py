from typing import Protocol

from openai import OpenAI


class Speech(Protocol):
    def transcribe(self, audio: bytes, filename: str) -> str: ...
    def speak(self, text: str) -> bytes: ...


class OpenAISpeech:
    def __init__(self, api_key: str, transcribe_model: str, speech_model: str, voice: str):
        self.client = OpenAI(api_key=api_key, timeout=60)
        self.transcribe_model = transcribe_model
        self.speech_model = speech_model
        self.voice = voice

    def transcribe(self, audio: bytes, filename: str) -> str:
        result = self.client.audio.transcriptions.create(
            model=self.transcribe_model,
            file=(filename, audio),
            prompt="A student asks about medical imaging: CT, MRI, DICOM, Hounsfield units.",
        )
        return result.text.strip()

    def speak(self, text: str) -> bytes:
        response = self.client.audio.speech.create(
            model=self.speech_model, voice=self.voice, input=text[:4000], response_format="mp3"
        )
        return response.content
