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

    # PostgreSQL & pgvector Database Settings
    postgres_host: str = Field(default="localhost")
    postgres_port: int = Field(default=5432)
    postgres_user: str = Field(default="postgres")
    postgres_password: str = Field(default="postgres")
    postgres_db: str = Field(default="procurement_rag")
    database_url: str = Field(default="")

    # Embedding Settings
    embedding_model_name: str = Field(default="all-MiniLM-L6-v2")
    embedding_dimension: int = Field(default=384)
    embedding_batch_size: int = Field(default=32)

    # Chunking Settings
    max_chunk_chars: int = Field(default=1200)
    min_chunk_chars: int = Field(default=150)
    chunk_overlap: int = Field(default=100)

    @property
    def is_llamaparse_configured(self) -> bool:
        """Return True if a valid LlamaParse API key is set."""
        key = self.llamaparse_api_key.strip()
        return bool(key and key != "your_llamaparse_api_key_here")

    @property
    def effective_database_url(self) -> str:
        """Return SQLAlchemy-compatible PostgreSQL connection string."""
        if self.database_url and self.database_url.strip():
            url = self.database_url.strip()
            if url.startswith("postgres://"):
                url = url.replace("postgres://", "postgresql+psycopg://", 1)
            elif url.startswith("postgresql://") and "+psycopg" not in url:
                url = url.replace("postgresql://", "postgresql+psycopg://", 1)
            return url
        return f"postgresql+psycopg://{self.postgres_user}:{self.postgres_password}@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"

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
        postgres_host=os.getenv("POSTGRES_HOST", "localhost"),
        postgres_port=int(os.getenv("POSTGRES_PORT", "5432")),
        postgres_user=os.getenv("POSTGRES_USER", "postgres"),
        postgres_password=os.getenv("POSTGRES_PASSWORD", "postgres"),
        postgres_db=os.getenv("POSTGRES_DB", "procurement_rag"),
        database_url=os.getenv("DATABASE_URL", ""),
        embedding_model_name=os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2"),
        embedding_dimension=int(os.getenv("EMBEDDING_DIMENSION", "384")),
        embedding_batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "32")),
        max_chunk_chars=int(os.getenv("MAX_CHUNK_CHARS", "1200")),
        min_chunk_chars=int(os.getenv("MIN_CHUNK_CHARS", "150")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "100")),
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
