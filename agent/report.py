"""Этап 5. Сборка отчёта в Markdown кодом по шаблону templates/report.md.j2."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from .config import TEMPLATES_DIR
from .criteria import ITEM_CRITERIA, SET_CRITERIA
from .quotes import QuoteIndex
from .readers import Document
from .schemas import DroppedFinding, ItemReport, Requirement, SetCheckResponse
from .verdict import summarize

STATUS_ICON = {"выполнен": "✅", "нарушен": "❌", "нельзя оценить": "❔"}


def _cell(value: object) -> str:
    """Безопасный текст для ячейки таблицы Markdown."""
    text = " ".join(str(value or "").split())
    return text.replace("|", "\\|")


def build_report(
    doc: Document,
    reqs: list[Requirement],
    items: list[ItemReport],
    set_res: SetCheckResponse | None,
    dropped: list[DroppedFinding],
    *,
    model: str,
    version: str,
    llm_calls: int | str = "—",
    quote_retries: int = 2,
    skipped_blocks: int = 0,
    author: str | None = None,
    run_date: datetime | None = None,
) -> str:
    env = Environment(loader=FileSystemLoader(str(TEMPLATES_DIR)), undefined=StrictUndefined,
                      trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=True)
    env.filters["cell"] = _cell

    block_index = [(b, QuoteIndex(b.text)) for b in doc.blocks]

    def locate(quote: str, req: Requirement | None = None) -> str:
        """Место цитаты: сначала блок самого требования, затем любой блок документа."""
        if req is not None:
            own = doc.block(req.block_id)
            if own and QuoteIndex(own.text).contains(quote):
                return own.location()
        for b, idx in block_index:
            if idx.contains(quote):
                return b.location()
        return req.location if req else "место в тексте: см. исходный документ"

    summary = summarize(items, set_res, len(reqs), sum(r.doc_id_assigned for r in reqs))
    text = env.get_template("report.md.j2").render(
        doc=doc, input_name=Path(doc.path).name,
        run_date=(run_date or datetime.now().astimezone()).strftime("%d.%m.%Y %H:%M %Z").strip(),
        model=model, version=version, llm_calls=llm_calls, quote_retries=quote_retries,
        skipped_blocks=skipped_blocks, author=author,
        reqs=reqs, req_by_id={r.req_id: r for r in reqs}, items=items, set_res=set_res,
        dropped=dropped, s=summary, locate=locate,
        criteria_titles={k: v[0] for k, v in ITEM_CRITERIA.items()},
        set_titles={k: v[0] for k, v in SET_CRITERIA.items()},
        status_icon=STATUS_ICON,
    )
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text
