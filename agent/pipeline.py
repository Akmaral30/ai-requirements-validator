"""Связывает этапы прогона: чтение → нарезка → проверка требований → проверка набора → отчёт."""

from __future__ import annotations

from pathlib import Path

from .cache import CachedLLM
from .check_items import check_items
from .check_set import check_set
from .config import Settings, load_settings
from .llm import GeminiClient, LLMClient, log
from .prompts import render
from .readers import read_document
from .report import build_report
from .segment import is_template_row, segment
from .version import agent_version


def _calls(llm) -> str | int:
    calls = getattr(llm, "calls", "—")
    hits = getattr(llm, "hits", 0)
    return f"{calls} (ещё {hits} ответов взято из кэша прошлого прогона)" if hits else calls


def run(input_path: str, output_path: str, *, llm: LLMClient | None = None,
        settings: Settings | None = None) -> Path:
    settings = settings or load_settings()

    log(f"Чтение документа: {input_path}")
    doc = read_document(input_path)
    log(f"  Документ «{doc.title}», формат {doc.format}, блоков текста: {len(doc.blocks)}")

    if llm is None:
        llm = GeminiClient(settings.api_key, settings.model,
                           request_interval_sec=settings.request_interval_sec,
                           max_retries=settings.max_retries,
                           timeout_sec=settings.llm_timeout_sec,
                           fallback_model=settings.fallback_model)
        # ответы сохраняются рядом с отчётом: оборвавшийся прогон продолжится с места сбоя
        llm = CachedLLM(llm, Path(output_path).parent / ".cache")
        log(f"  Кэш ответов модели: {Path(output_path).parent / '.cache'}")
    system = render("system")

    reqs, dropped = segment(doc, llm, settings, system)
    log(f"  Выделено требований: {len(reqs)}")

    items, set_res = [], None
    if reqs:
        items, d2 = check_items(doc, reqs, llm, settings, system)
        set_res, d3 = check_set(doc, reqs, llm, settings, system)
        dropped += d2 + d3

    report = build_report(doc, reqs, items, set_res, dropped,
                          model=llm.describe() if hasattr(llm, "describe") else llm.model_name, version=agent_version(),
                          llm_calls=_calls(llm), quote_retries=settings.quote_retries,
                          skipped_blocks=sum(is_template_row(b) for b in doc.blocks),
                          author=settings.report_author)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    log(f"Готово. Отчёт записан: {out.resolve()}")
    return out
