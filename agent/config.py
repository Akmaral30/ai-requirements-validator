"""Настройки агента: читаются из .env и переменных окружения."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from .errors import AgentError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = PROJECT_ROOT / "prompts"
TEMPLATES_DIR = PROJECT_ROOT / "templates"

DEFAULT_MODEL = "gemini-3.8-flash"


def _number(name: str, default, cast):
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return cast(value.replace(",", "."))
    except ValueError:
        raise AgentError(f"Неверное значение {name}={value!r} в .env: нужно число.") from None


def _int(name: str, default: int) -> int:
    return _number(name, default, int)


def _float(name: str, default: float) -> float:
    return _number(name, default, float)


@dataclass
class Settings:
    api_key: str | None
    model: str
    fallback_model: list[str] | None = None  # одна или несколько через запятую
    report_author: str | None = None  # кто запускал прогон — строка «Участник» в паспорте
    batch_size: int = 5
    request_interval_sec: float = 4.0
    max_retries: int = 5
    llm_timeout_sec: float = 180.0
    quote_retries: int = 2
    # Сколько символов документа давать модели как контекст при проверке требований
    doc_context_chars: int = 40_000
    # Размер куска документа (в символах) для нарезки на требования
    segment_chunk_chars: int = 6_000


def load_settings() -> Settings:
    # .env из корня проекта, затем из текущей папки (если запускают из другого места)
    load_dotenv(PROJECT_ROOT / ".env")
    load_dotenv(Path.cwd() / ".env")
    return Settings(
        api_key=(os.getenv("GEMINI_API_KEY") or "").strip() or None,
        model=(os.getenv("GEMINI_MODEL") or "").strip() or DEFAULT_MODEL,
        report_author=(os.getenv("REPORT_AUTHOR") or "").strip() or None,
        fallback_model=[m.strip() for m in (os.getenv("GEMINI_FALLBACK_MODEL") or "").split(",") if m.strip()] or None,
        batch_size=max(1, _int("BATCH_SIZE", 5)),
        request_interval_sec=max(0.0, _float("REQUEST_INTERVAL_SEC", 4.0)),
        max_retries=max(1, _int("MAX_RETRIES", 5)),
        llm_timeout_sec=max(10.0, _float("LLM_TIMEOUT_SEC", 180.0)),
        quote_retries=max(0, _int("QUOTE_RETRIES", 2)),
        doc_context_chars=max(0, _int("DOC_CONTEXT_CHARS", 40_000)),
        segment_chunk_chars=max(500, _int("SEGMENT_CHUNK_CHARS", 6_000)),
    )
