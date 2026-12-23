from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TUTOR_", env_file=".env", extra="ignore")

    vision_llm: str = "anthropic:claude-sonnet-5-6"  # any vision model init_chat_model accepts
    openai_api_key: str = ""  # speech in and out are switched off without it
    transcribe_model: str = "gpt-transcribe"
    speech_model: str = "gpt-4o-mini-tts"
    speech_voice: str = "alloy"

    max_upload_mb: int = 20
    max_sessions: int = 200
    max_messages: int = 20  # recent messages kept for each session
    max_images: int = 3  # recent images sent back to the model


@lru_cache
def get_settings() -> Settings:
    return Settings()
