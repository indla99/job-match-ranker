import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


class Settings:
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "claude-sonnet-4-20250514")
    DATABASE_PATH: str = os.getenv("DATABASE_PATH", "analyses.db")
    RATE_LIMIT: str = "10/minute"
    APP_API_KEY: str = os.getenv("APP_API_KEY", "")  # optional: protect endpoints


settings = Settings()
