"""Application configuration and logging setup."""

import logging
import os
import sys
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Load .env file from project root
load_dotenv(PROJECT_ROOT / ".env")


class Settings(BaseModel):
    """Application settings loaded from environment variables."""

    app_name: str = Field(default="procurement-ai")
    app_env: str = Field(default="development")
    log_level: str = Field(default="INFO")
    llamaparse_api_key: str = Field(default="")

    @property
    def is_llamaparse_configured(self) -> bool:
        """Return True if a valid LlamaParse API key is set."""
        key = self.llamaparse_api_key.strip()
        return bool(key and key != "your_llamaparse_api_key_here")

    @property
    def data_raw_dir(self) -> Path:
        return PROJECT_ROOT / "data" / "raw"

    @property
    def data_processed_dir(self) -> Path:
        return PROJECT_ROOT / "data" / "processed"


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings(
        app_name=os.getenv("APP_NAME", "procurement-ai"),
        app_env=os.getenv("APP_ENV", "development"),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        llamaparse_api_key=os.getenv("LLAMAPARSE_API_KEY", ""),
    )


def setup_logging() -> logging.Logger:
    """Configure and return the root logger."""
    settings = get_settings()
    level = getattr(logging, settings.log_level.upper(), logging.INFO)

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    return logging.getLogger(settings.app_name)


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a named logger."""
    settings = get_settings()
    return logging.getLogger(name or settings.app_name)
