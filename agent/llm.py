"""Слой работы с LLM.

Интерфейс один: ``LLMClient.generate(prompt, system=..., schema=...) -> str`` (текст JSON).
Чтобы подключить другую модель, напишите класс с тем же методом и атрибутом
``model_name`` и передайте его в ``pipeline.run``.

``ask_json`` поверх любого клиента: просит JSON, проверяет его pydantic-схемой
и при невалидном ответе повторяет запрос, сообщая модели об ошибке.
"""

from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter
from typing import Callable, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from .errors import LLMError, MissingApiKeyError

T = TypeVar("T", bound=BaseModel)

TRANSIENT_CODES = {408, 429, 500, 502, 503, 504}


class LLMClient(Protocol):
    model_name: str

    def generate(self, prompt: str, *, system: str, schema: dict) -> str: ...


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# ---------- JSON-схема для модели ----------

def inline_schema(model: type[BaseModel]) -> dict:
    """JSON-схема pydantic без $ref/$defs и служебных title — так её надёжнее понимают модели."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(dict(defs[node["$ref"].rsplit("/", 1)[-1]]))
            return {k: walk(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


# ---------- Gemini ----------

class GeminiClient:
    def __init__(
        self,
        api_key: str | None,
        model: str,
        *,
        request_interval_sec: float = 4.0,
        max_retries: int = 5,
        timeout_sec: float = 180.0,
        fallback_model: str | list[str] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key:
            raise MissingApiKeyError()
        from google import genai
        from google.genai import types

        # timeout — чтобы зависший ответ считался сбоем и повторялся, а не ждал бесконечно
        self._client = genai.Client(api_key=api_key,
                                    http_options=types.HttpOptions(timeout=int(timeout_sec * 1000)))
        self.model_name = model
        self.primary_model = model
        # запасная модель: включается, если основная недоступна после всех повторов (перегрузка, квота)
        # можно одну модель или список: при недоступности агент идёт по нему по порядку
        chain = [fallback_model] if isinstance(fallback_model, str) else list(fallback_model or [])
        self.fallback_models = [m for m in dict.fromkeys(x.strip() for x in chain) if m and m != model]
        self.fallback_model = self.fallback_models[0] if self.fallback_models else None
        self.usage: Counter[str] = Counter()  # успешные ответы по моделям — для паспорта отчёта
        self.request_interval_sec = request_interval_sec
        self.max_retries = max_retries
        self._sleep = sleep
        self._last_call = 0.0
        self._use_schema = True
        self.calls = 0

    def _throttle(self) -> None:
        wait = self._last_call + self.request_interval_sec - time.monotonic()
        if wait > 0:
            self._sleep(wait)
        self._last_call = time.monotonic()

    @staticmethod
    def _retry_delay(err: Exception, attempt: int) -> float:
        m = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", str(err))
        if m:
            return min(float(m.group(1)) + 1, 120.0)
        return min(2.0 * (2 ** attempt), 60.0)  # 2, 4, 8, 16, 32, 60…

    def generate(self, prompt: str, *, system: str, schema: dict) -> str:
        from google.genai import errors, types

        last: Exception | None = None
        for attempt in range(self.max_retries):
            self._throttle()
            cfg = dict(temperature=0.0, system_instruction=system,
                       response_mime_type="application/json")
            if self._use_schema:
                cfg["response_json_schema"] = schema
            contents = prompt
            if not self._use_schema:
                contents = prompt + "\n\nJSON-схема ответа:\n" + json.dumps(schema, ensure_ascii=False)
            try:
                self.calls += 1
                resp = self._client.models.generate_content(
                    model=self.model_name, contents=contents,
                    config=types.GenerateContentConfig(**cfg),
                )
                text = resp.text
                if not text:
                    raise LLMError("Модель вернула пустой ответ")
                self.usage[self.model_name] += 1
                return text
            except errors.APIError as e:
                last = e
                code = getattr(e, "code", None)
                if code in TRANSIENT_CODES:
                    delay = self._retry_delay(e, attempt)
                    log(f"  ! Ошибка {code} от Gemini, повтор через {delay:.0f} с "
                        f"(попытка {attempt + 1}/{self.max_retries})")
                    self._sleep(delay)
                    continue
                if code == 400 and self._use_schema and "schema" in str(e).lower():
                    log("  ! Модель не приняла JSON-схему, повторяю со схемой в тексте запроса")
                    self._use_schema = False
                    continue
                if code in (401, 403):
                    raise LLMError(f"Ключ Gemini API отклонён (код {code}). Проверьте GEMINI_API_KEY в .env.") from e
                if code == 404:
                    raise LLMError(
                        f"Модель «{self.model_name}» не найдена. Проверьте GEMINI_MODEL в .env "
                        "(список моделей: https://ai.google.dev/gemini-api/docs/models)."
                    ) from e
                raise LLMError(f"Ошибка Gemini API (код {code}): {e}") from e
            except LLMError as e:
                last = e
                self._sleep(self._retry_delay(e, attempt))
            except Exception as e:  # сетевые сбои
                last = e
                delay = self._retry_delay(e, attempt)
                log(f"  ! Сетевая ошибка ({type(e).__name__}), повтор через {delay:.0f} с")
                self._sleep(delay)
        chain = [self.primary_model, *self.fallback_models]
        pos = chain.index(self.model_name) if self.model_name in chain else len(chain) - 1
        if pos + 1 < len(chain):
            nxt = chain[pos + 1]
            log(f"  ! Модель {self.model_name} недоступна после {self.max_retries} попыток — "
                f"переключаюсь на запасную {nxt}")
            self.model_name = nxt
            return self.generate(prompt, system=system, schema=schema)
        raise LLMError(f"Gemini не ответил после {self.max_retries} попыток: {last}")

    def describe(self) -> str:
        """Строка для паспорта: какие модели реально отвечали."""
        if not self.usage or set(self.usage) == {self.primary_model}:
            return self.primary_model
        parts = ", ".join(f"{m} — {n} запрос(ов)" for m, n in self.usage.items())
        if self.primary_model not in self.usage:
            if len(self.usage) == 1:
                return (f"{next(iter(self.usage))} — запасная модель: основная {self.primary_model} "
                        f"была недоступна (перегрузка или квота)")
            return f"{parts} — запасные модели: основная {self.primary_model} была недоступна"
        return f"{parts} (запасная включилась, когда {self.primary_model} была недоступна)"


# ---------- структурированный запрос ----------

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.S)


def _extract_json(text: str) -> str:
    text = _FENCE.sub("", text.strip())
    return text


def ask_json(
    llm: LLMClient,
    prompt: str,
    model: type[T],
    *,
    system: str,
    max_attempts: int = 3,
    validate: Callable[[T], list[str]] | None = None,
) -> T:
    """Запросить JSON по схеме; при невалидном ответе — повторный запрос с описанием ошибки.

    ``validate`` — дополнительная проверка смысла (например, все ли критерии на месте);
    возвращает список проблем, пустой — всё хорошо.
    """
    schema = inline_schema(model)
    feedback = ""
    for attempt in range(1, max_attempts + 1):
        text = llm.generate(prompt + feedback, system=system, schema=schema)
        try:
            parsed = model.model_validate_json(_extract_json(text))
        except ValidationError as e:
            problems = [f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()[:10]]
        else:
            problems = validate(parsed) if validate else []
            if not problems:
                return parsed
        log(f"  ! Ответ модели не прошёл проверку (попытка {attempt}/{max_attempts}): {problems[0]}")
        feedback = (
            "\n\nВНИМАНИЕ: предыдущий ответ отклонён. Исправь ошибки и верни JSON строго по схеме:\n- "
            + "\n- ".join(problems)
        )
    raise LLMError(
        f"Модель не вернула корректный JSON по схеме {model.__name__} за {max_attempts} попытки."
    )
