"""Кэш ответов модели: чтобы оборвавшийся прогон продолжился с места сбоя.

Ключ — хэш системного промпта, текста запроса и JSON-схемы. При temperature = 0
повторный тот же запрос дал бы тот же ответ, поэтому брать его из кэша корректно:
квота и время не тратятся, а результат прогона не меняется.

Кэш лежит рядом с отчётом, в папке .cache (output/ не попадает в git).
Чтобы прогнать всё заново, удалите эту папку.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from .llm import LLMClient


class CachedLLM:
    def __init__(self, inner: LLMClient, cache_dir: Path) -> None:
        self.inner = inner
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.cached_usage: Counter[str] = Counter()  # какие модели дали ответы из кэша

    @property
    def model_name(self) -> str:
        return self.inner.model_name

    @property
    def calls(self):
        return getattr(self.inner, "calls", "—")

    @staticmethod
    def _key(prompt: str, system: str, schema: dict) -> str:
        raw = json.dumps([system, prompt, schema], ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def generate(self, prompt: str, *, system: str, schema: dict) -> str:
        path = self.dir / f"{self._key(prompt, system, schema)}.json"
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            text = entry["text"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
        else:
            self.hits += 1
            self.cached_usage[entry.get("model", "?")] += 1
            return text
        text = self.inner.generate(prompt, system=system, schema=schema)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"model": self.inner.model_name, "text": text}, ensure_ascii=False),
                       encoding="utf-8")
        os.replace(tmp, path)  # атомарно: оборванная запись не испортит кэш
        return text

    def describe(self) -> str:
        usage = Counter(getattr(self.inner, "usage", {}))
        usage.update(self.cached_usage)
        primary = getattr(self.inner, "primary_model", self.inner.model_name)
        if hasattr(self.inner, "usage"):
            saved = self.inner.usage
            self.inner.usage = usage  # описание считает и ответы из кэша
            try:
                return self.inner.describe()
            finally:
                self.inner.usage = saved
        return primary
