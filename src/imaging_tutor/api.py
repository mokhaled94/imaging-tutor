import base64
import logging
from functools import lru_cache
from pathlib import PurePath
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from langchain.chat_models import init_chat_model
from pydantic import BaseModel

from .config import get_settings
from .images import ImageError, to_clean_png
from .speech import OpenAISpeech, Speech
from .tutor import Mode, SessionStore, Tutor

log = logging.getLogger("uvicorn.error")
app = FastAPI(title="Imaging Tutor", version="0.1.0")

AUDIO_TYPES = {".wav", ".mp3", ".m4a", ".webm", ".ogg", ".flac"}


@lru_cache
def get_store() -> SessionStore:
    return SessionStore(get_settings().max_sessions)


@lru_cache
def get_tutor() -> Tutor:
    s = get_settings()
    return Tutor(init_chat_model(s.vision_llm), s.max_messages, s.max_images)


@lru_cache
def get_speech() -> Speech | None:
    s = get_settings()
    if not s.openai_api_key:
        return None
    return OpenAISpeech(s.openai_api_key, s.transcribe_model, s.speech_model, s.speech_voice)


Store = Annotated[SessionStore, Depends(get_store)]
SpeechDep = Annotated[Speech | None, Depends(get_speech)]


class SessionOut(BaseModel):
    session_id: str
    speech_available: bool


class TurnOut(BaseModel):
    question: str
    answer: str
    image_png_base64: str | None = None
    audio_mp3_base64: str | None = None
    warning: str | None = None


def read(upload: UploadFile) -> bytes:
    limit = get_settings().max_upload_mb * 1024 * 1024
    data = upload.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"Files are limited to {get_settings().max_upload_mb} MB")
    return data


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/sessions", status_code=201)
def create_session(store: Store, speech: SpeechDep) -> SessionOut:
    return SessionOut(session_id=store.create(), speech_available=speech is not None)


@app.delete("/sessions/{session_id}", status_code=204)
def delete_session(session_id: str, store: Store) -> None:
    store.delete(session_id)


@app.post("/sessions/{session_id}/turns")
def take_turn(
    session_id: str,
    store: Store,
    tutor: Annotated[Tutor, Depends(get_tutor)],
    speech: SpeechDep,
    text: Annotated[str, Form(max_length=4000)] = "",
    mode: Annotated[Mode, Form()] = "explain",
    speak: Annotated[bool, Form()] = False,
    image: Annotated[UploadFile | None, File()] = None,
    audio: Annotated[UploadFile | None, File()] = None,
) -> TurnOut:
    """Route each kind of input: image -> cleaned PNG, audio -> text, then ask the tutor."""
    session = store.get(session_id)
    if session is None:
        raise HTTPException(404, "Unknown or expired session")
    if (audio or speak) and speech is None:
        raise HTTPException(503, "Speech needs TUTOR_OPENAI_API_KEY to be set")

    png = None
    if image:
        try:
            png = to_clean_png(read(image))
        except ImageError as exc:
            raise HTTPException(422, str(exc)) from exc

    question = text.strip()
    if audio:
        suffix = PurePath(audio.filename or "").suffix.lower()
        if suffix not in AUDIO_TYPES:
            raise HTTPException(415, f"Supported audio: {', '.join(sorted(AUDIO_TYPES))}")
        try:
            heard = speech.transcribe(read(audio), f"question{suffix}")
        except HTTPException:
            raise
        except Exception as exc:
            log.warning("transcription failed: %s", type(exc).__name__)
            raise HTTPException(502, "Could not transcribe the recording") from None
        question = f"{question}\n{heard}".strip()
    if not question:
        if png is None:
            raise HTTPException(422, "Send some text, a recording or an image")
        question = "What am I looking at?"

    try:
        answer = tutor.reply(session, question, png, mode)
    except Exception as exc:
        log.warning("model call failed: %s", type(exc).__name__)
        raise HTTPException(502, "The model could not answer. Try again.") from None

    out = TurnOut(question=question, answer=answer)
    if png:
        out.image_png_base64 = base64.b64encode(png).decode()
    if speak:
        try:
            out.audio_mp3_base64 = base64.b64encode(speech.speak(answer)).decode()
        except Exception as exc:  # the written answer is still useful
            log.warning("speech synthesis failed: %s", type(exc).__name__)
            out.warning = "The answer could not be read aloud."
    return out
