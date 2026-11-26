"""Этап 2. Нарезка документа на отдельные требования через LLM."""

from __future__ import annotations

import re

from .config import Settings
from .llm import LLMClient, ask_json, log
from .prompts import render
from .quotes import _ELLIPSIS, QuoteIndex, normalize
from .readers import Block, Document
from .schemas import DroppedFinding, Requirement, SegmentItem, SegmentResponse

ASSIGNED_PREFIX = "АГ-"  # номера, присвоенные агентом
_LEADING_BULLET = re.compile(r"^[•▪◦*\-–]\s+")  # маркер списка из PDF не часть цитаты


def _id_key(value: str) -> str:
    """«п. 3.» → «3», «Ф-1» → «ф-1»: для сравнения номера модели с номером в документе."""
    v = re.sub(r"^\s*(?:п\.|пункт)\s*", "", value.strip(), flags=re.I)
    return re.sub(r"[\s.)]+$", "", v).replace("‑", "-").casefold()


_OPTION = r"(?:да|нет|не требуется|н/?а|n/?a|yes|no)"
_OPTIONS_CELL = re.compile(rf"^{_OPTION}(?:\s*/\s*{_OPTION})+$", re.I)  # «Да / Нет / Не требуется»


def is_template_row(block: Block) -> bool:
    """Незаполненная строка шаблона: все ячейки пустые или в двух и более — только варианты выбора."""
    if block.kind != "table_row":
        return False
    cells = [c.strip() for c in block.text.strip().strip("|").split("|")]
    filled = [c for c in cells if c]
    if not filled:
        return True
    return sum(1 for c in filled if _OPTIONS_CELL.match(c)) >= 2


def chunk_blocks(blocks: list[Block], max_chars: int) -> list[list[Block]]:
    """Делит блоки на куски не длиннее max_chars, не разрывая блоки."""
    chunks: list[list[Block]] = []
    cur: list[Block] = []
    size = 0
    for b in blocks:
        length = len(b.text) + len(b.context or "") + 80
        if cur and size + length > max_chars:
            chunks.append(cur)
            cur, size = [], 0
        cur.append(b)
        size += length
    if cur:
        chunks.append(cur)
    return chunks


def format_blocks(blocks: list[Block]) -> str:
    out = []
    for b in blocks:
        head = f"[B{b.id}] ({b.location()}; тип блока: {b.kind})"
        if b.context:
            head += f"\nШапка таблицы: {b.context}"
        out.append(f"{head}\n{b.text}")
    return "\n\n".join(out)


class _Locator:
    """Ищет, в каком блоке находится цитата."""

    def __init__(self, doc: Document) -> None:
        self.doc = doc
        self.index = {b.id: QuoteIndex(b.text) for b in doc.blocks}

    def find_block(self, quote: str, hint: int) -> int | None:
        if hint in self.index and self.index[hint].contains(quote):
            return hint
        for bid, idx in self.index.items():
            if idx.contains(quote):
                return bid
        return None


def _segment_chunk(
    doc: Document, chunk: list[Block], llm: LLMClient, settings: Settings,
    locator: _Locator, system: str, dropped: list[DroppedFinding],
) -> list[SegmentItem]:
    allowed = {b.id for b in chunk}
    prompt = render("segment", title=doc.title, blocks=format_blocks(chunk))

    def validate(resp: SegmentResponse) -> list[str]:
        return [f"block_id {it.block_id} нет в списке блоков этого фрагмента"
                for it in resp.requirements if it.block_id not in allowed]

    items = ask_json(llm, prompt, SegmentResponse, system=system,
                     max_attempts=settings.max_retries, validate=validate).requirements

    good: list[SegmentItem] = []
    for attempt in range(settings.quote_retries + 1):
        bad: list[SegmentItem] = []
        for it in items:
            bid = locator.find_block(it.quote, it.block_id)
            if bid is None:
                bad.append(it)
            else:
                good.append(it.model_copy(update={"block_id": bid}))
        if not bad:
            break
        if attempt == settings.quote_retries:
            for it in bad:
                log(f"  ! Цитата не найдена в документе, требование отброшено: «{it.quote[:60]}»")
                dropped.append(DroppedFinding(stage="нарезка", where=f"блок B{it.block_id}", quote=it.quote))
            break
        log(f"  ! {len(bad)} цитат(ы) не найдены дословно — перезапрашиваю")
        listing = "\n".join(f"- block_id {it.block_id}: «{it.quote}»" for it in bad)
        items = ask_json(llm, prompt + render("fix_quotes", bad=listing), SegmentResponse,
                         system=system, max_attempts=settings.max_retries, validate=validate).requirements
    return good


def segment(doc: Document, llm: LLMClient, settings: Settings, system: str
            ) -> tuple[list[Requirement], list[DroppedFinding]]:
    locator = _Locator(doc)
    dropped: list[DroppedFinding] = []
    blocks = [b for b in doc.blocks if not is_template_row(b)]
    skipped = len(doc.blocks) - len(blocks)
    if skipped:
        log(f"  Пропущено незаполненных строк шаблона (чек-листы, подписи): {skipped}")
    chunks = chunk_blocks(blocks, settings.segment_chunk_chars)
    found: list[SegmentItem] = []
    for n, chunk in enumerate(chunks, start=1):
        log(f"Нарезка: фрагмент {n}/{len(chunks)} (блоки B{chunk[0].id}–B{chunk[-1].id})")
        found.extend(_segment_chunk(doc, chunk, llm, settings, locator, system, dropped))

    # убрать повторы и упорядочить по месту в документе
    seen: set[tuple[int, str]] = set()
    unique: list[SegmentItem] = []
    for it in found:
        key = (it.block_id, normalize(it.quote))
        if key not in seen:
            seen.add(key)
            unique.append(it)

    def order(it: SegmentItem) -> tuple[int, int]:
        block = doc.block(it.block_id)
        head = normalize(_ELLIPSIS.split(it.quote)[0])[:30]
        pos = normalize(block.text).find(head) if block else 0
        return it.block_id, max(pos, 0)

    unique.sort(key=order)

    reqs: list[Requirement] = []
    assigned_no = 0
    for i, it in enumerate(unique, start=1):
        block = doc.block(it.block_id)
        assert block is not None
        doc_id = it.doc_id.strip()
        if block.item:
            # номер есть в документе: берём ответ модели, если он с ним согласуется
            assigned = False
            if _id_key(doc_id) != _id_key(block.item):
                doc_id = block.item if not block.item.isdigit() else f"п. {block.item}"
        else:
            assigned = True
            assigned_no += 1
            doc_id = f"{ASSIGNED_PREFIX}{assigned_no:02d}"
        reqs.append(Requirement(
            req_id=f"REQ-{i:03d}", doc_id=doc_id, doc_id_assigned=assigned,
            quote=_LEADING_BULLET.sub("", it.quote.strip()), summary=it.summary.strip(), kind=it.kind.strip(),
            location=block.location(), block_id=block.id,
        ))
    return reqs, dropped
