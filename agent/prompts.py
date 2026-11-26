"""Загрузка промптов из папки prompts/. Подстановки вида {{name}}."""

from __future__ import annotations

import re

from .config import PROMPTS_DIR

_VAR = re.compile(r"\{\{\s*(\w+)\s*\}\}")


def render(prompt_name: str, /, **values: str) -> str:
    text = (PROMPTS_DIR / f"{prompt_name}.md").read_text(encoding="utf-8")

    def sub(m: re.Match) -> str:
        key = m.group(1)
        if key not in values:
            raise KeyError(f"В промпте {prompt_name}.md нет значения для {{{{{key}}}}}")
        return str(values[key])

    return _VAR.sub(sub, text)
