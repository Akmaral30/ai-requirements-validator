"""Поддельная LLM для тестов: без сети, отвечает заготовками."""

from __future__ import annotations

import json
from typing import Callable


class FakeLLM:
    """``handler(prompt, schema) -> dict | str`` решает, что ответить.

    Возвращённый dict сериализуется в JSON; str отдаётся как есть
    (так можно имитировать битый JSON).
    """

    model_name = "fake-model"

    def __init__(self, handler: Callable[[str, dict], object]) -> None:
        self.handler = handler
        self.prompts: list[str] = []

    def generate(self, prompt: str, *, system: str, schema: dict) -> str:
        self.prompts.append(prompt)
        out = self.handler(prompt, schema)
        return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)


def schema_kind(schema: dict) -> str:
    props = set(schema.get("properties", {}))
    if "requirements" in props:
        return "segment"
    if "results" in props:
        return "items"
    if props == {"conflicts"}:
        return "conflicts"
    if "conflicts" in props:
        return "set"
    return "unknown"
