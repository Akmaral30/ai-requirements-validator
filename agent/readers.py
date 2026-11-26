"""Этап 1. Извлечение текста из документа с привязкой к месту.

Документ превращается в список блоков (абзац, пункт списка, строка таблицы,
блок кода). У каждого блока запоминается место: страница (PDF), раздел,
строка (MD/TXT), абзац (DOCX) и номер пункта, если он есть в тексте.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .errors import (
    AgentError,
    DocumentReadError,
    EmptyDocumentError,
    InputFileNotFoundError,
    PdfNoTextLayerError,
    UnsupportedFormatError,
)

SUPPORTED = {".pdf", ".md", ".markdown", ".txt", ".docx"}


@dataclass
class Block:
    id: int
    text: str
    kind: str = "paragraph"  # paragraph | list | table_row | code
    section: str = ""
    page: int | None = None
    line: int | None = None
    paragraph: int | None = None
    item: str | None = None  # номер пункта из документа: «Ф-1», «2», «4.3.1»
    context: str | None = None  # для строк таблицы — строка заголовков

    def location(self) -> str:
        parts: list[str] = []
        if self.page is not None:
            parts.append(f"стр. {self.page}")
        if self.section:
            parts.append(f"раздел «{self.section}»")
        if self.item:
            parts.append(f"п. {self.item}")
        if self.kind == "table_row":
            parts.append("строка таблицы")
        if self.line is not None:
            parts.append(f"строка {self.line}")
        if self.paragraph is not None:
            parts.append(f"абзац {self.paragraph}")
        return ", ".join(parts) or "без привязки"


@dataclass
class Document:
    path: str
    title: str
    format: str
    raw_text: str
    blocks: list[Block] = field(default_factory=list)

    def block(self, block_id: int) -> Block | None:
        for b in self.blocks:
            if b.id == block_id:
                return b
        return None


# ---------- общие помощники ----------

_MD_INLINE = re.compile(r"(\*\*|__|`)")
_LIST_MARK = re.compile(r"^\s*(?:[-*+•]|(\d+)[.)])\s+")
_ITEM_NUM = re.compile(
    r"^\s*(?:\*\*)?\s*([A-Za-zА-Яа-яЁё]{1,6}[-‑]\d+(?:\.\d+)*|\d+(?:\.\d+)+)[.)]?(?:\*\*)?(?=\s|$)"
)
_HEADING_NUM = re.compile(r"^\d+(?:\.\d+)*\.?\s+\S")


def _clean_inline(text: str) -> str:
    return _MD_INLINE.sub("", text).strip()


def _detect_item(text: str, list_number: str | None = None) -> str | None:
    lm = _LIST_MARK.match(text)
    if list_number is None and lm:
        list_number = lm.group(1)  # «3. Текст» — номер пункта нумерованного списка
    body = text[lm.end():] if lm else text
    m = _ITEM_NUM.match(body)
    if m:
        return m.group(1)
    return list_number


class _Builder:
    def __init__(self) -> None:
        self.blocks: list[Block] = []

    def add(self, text: str, **kw) -> Block | None:
        text = text.strip()
        if not text:
            return None
        b = Block(id=len(self.blocks) + 1, text=text, **kw)
        self.blocks.append(b)
        return b


# ---------- Markdown и TXT ----------

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_HR = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")


def parse_markdown(text: str) -> tuple[str | None, list[Block]]:
    """Возвращает (заголовок документа, блоки). Подходит и для простого текста."""
    lines = text.splitlines()
    b = _Builder()
    sections: list[tuple[int, str]] = []
    title: str | None = None

    def section() -> str:
        return " › ".join(s for _, s in sections)

    cur: list[str] = []  # текущий абзац / пункт списка
    cur_start = 0
    cur_kind = "paragraph"
    cur_list_num: str | None = None
    table_header: str | None = None

    def flush() -> None:
        nonlocal cur, cur_kind, cur_list_num
        if cur:
            joined = " ".join(s.strip() for s in cur)
            b.add(joined, kind=cur_kind, section=section(), line=cur_start,
                  item=_detect_item(joined, cur_list_num))
        cur, cur_kind, cur_list_num = [], "paragraph", None

    i = 0
    while i < len(lines):
        line = lines[i]
        n = i + 1
        stripped = line.strip()

        if stripped.startswith("```"):  # блок кода целиком
            flush()
            start = n
            body: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                body.append(lines[i])
                i += 1
            b.add("\n".join(body), kind="code", section=section(), line=start + 1)
            i += 1
            continue

        h = _HEADING.match(line)
        if h:
            flush()
            table_header = None
            level, name = len(h.group(1)), _clean_inline(h.group(2))
            if title is None and level == 1:
                title = name  # название документа не дублируем в пути раздела
                i += 1
                continue
            while sections and sections[-1][0] >= level:
                sections.pop()
            sections.append((level, name))
            i += 1
            continue

        if stripped.startswith("|"):
            flush()
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            if table_header is None and _TABLE_SEP.match(nxt):
                table_header = stripped
                i += 2
                continue
            if not _TABLE_SEP.match(stripped):
                b.add(stripped, kind="table_row", section=section(), line=n,
                      context=table_header)
            i += 1
            continue
        table_header = None

        if not stripped or _HR.match(stripped):
            flush()
            i += 1
            continue

        lm = _LIST_MARK.match(line)
        if lm:
            flush()
            cur, cur_start, cur_kind, cur_list_num = [line], n, "list", lm.group(1)
            i += 1
            continue

        if not cur:
            cur_start = n
        cur.append(line)
        i += 1
    flush()
    return title, b.blocks


def read_markdown(path: Path) -> Document:
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1251")  # частая кодировка русских .txt из Windows
    title, blocks = parse_markdown(text)
    return Document(str(path), title or path.stem, path.suffix.lower().lstrip("."), text, blocks)


# ---------- PDF ----------

_SENTENCE_END = (".", ":", ";", "!", "?")


# «1. Общие сведения», «2.3 Ограничения» — номер с точкой, затем заглавная буква
_PDF_HEADING = re.compile(r"^(?:\d+\.)+\d*\s+[A-ZА-ЯЁ]|^\d+(?:\.\d+)+\s+[A-ZА-ЯЁ]")
# слова, по которым видно, что это требование, а не заголовок
_REQ_WORDS = re.compile(
    r"\b(?:должн|обязан|необходимо|нужно|может|могут|запрещ|разреш|не допуска|выполня|отправля|"
    r"обеспечива|хран[иья]|показыва|позволя|shall|must|should)", re.I)


def _is_pdf_heading(line: str, next_line: str = "") -> bool:
    s = line.strip()
    if not _PDF_HEADING.match(s) or len(s) > 70 or s.endswith((".", ";", ",", ":")):
        return False
    if len(s.split()) > 8 or _REQ_WORDS.search(s):
        return False
    nxt = next_line.strip()
    if nxt and nxt[0].islower():  # следующая строка — продолжение этой, значит это перенос пункта
        return False
    return True


def _looks_like_title(line: str) -> bool:
    s = line.strip()
    return (len(s) <= 120 and not _LIST_MARK.match(s) and not _ITEM_NUM.match(s)
            and not _PDF_HEADING.match(s) and not _REQ_WORDS.search(s))


def read_pdf(path: Path) -> Document:
    import pdfplumber

    pages: list[str] = []
    with pdfplumber.open(str(path)) as pdf:
        meta_title = (pdf.metadata or {}).get("Title")
        for page in pdf.pages:
            pages.append(page.extract_text() or "")
    if len("".join(pages).split()) == 0 or sum(len(p.strip()) for p in pages) < 30:
        raise PdfNoTextLayerError(str(path))

    b = _Builder()
    section = ""
    title: str | None = meta_title.strip() if isinstance(meta_title, str) and meta_title.strip() else None
    for page_no, page_text in enumerate(pages, start=1):
        cur: list[str] = []
        cur_line = 0

        def flush() -> None:
            nonlocal cur
            if cur:
                joined = " ".join(s.strip() for s in cur)
                b.add(joined, kind="paragraph", section=section, page=page_no,
                      line=cur_line, item=_detect_item(joined))
            cur = []

        lines = page_text.splitlines()
        first_line = next((i for i, x in enumerate(lines, start=1) if x.strip()), 0)
        for ln, line in enumerate(lines, start=1):
            s = line.strip()
            if not s:
                flush()
                continue
            if page_no == 1 and ln == first_line and (title == s or (title is None and _looks_like_title(s))):
                title = s  # первая строка первой страницы — название документа
                continue
            if _is_pdf_heading(s, next((x for x in lines[ln:] if x.strip()), "")):
                flush()
                section = s
                continue
            starts_new = bool(_LIST_MARK.match(s) or _ITEM_NUM.match(s))
            prev_ended = bool(cur) and cur[-1].rstrip().endswith(_SENTENCE_END)
            if not cur or starts_new or (prev_ended and not s[0].islower()):
                flush()
                cur_line = ln
            cur.append(s)
        flush()
    raw = "\n".join(pages)
    return Document(str(path), title or path.stem, "pdf", raw, b.blocks)


# ---------- DOCX ----------

def _is_header_row(row) -> bool:
    """Шапка таблицы: строка помечена «повторять как заголовок» или весь текст в ней жирный."""
    from docx.oxml.ns import qn

    tr_pr = row._tr.trPr
    if tr_pr is not None and tr_pr.find(qn("w:tblHeader")) is not None:
        return True
    runs = [r for c in row.cells for p in c.paragraphs for r in p.runs if r.text.strip()]
    return bool(runs) and all(r.bold for r in runs)


def read_docx(path: Path) -> Document:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    d = docx.Document(str(path))
    b = _Builder()
    raw: list[str] = []
    sections: list[tuple[int, str]] = []
    title: str | None = (d.core_properties.title or "").strip() or None
    para_no = 0

    def section() -> str:
        return " › ".join(s for _, s in sections)

    for el in d.element.body.iterchildren():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(el, d)
            text = p.text.strip()
            if not text:
                continue
            raw.append(text)
            style = (p.style.name if p.style is not None else "") or ""
            m = re.match(r"(?:Heading|Заголовок)\s*(\d+)", style)
            if m or style == "Title":
                level = int(m.group(1)) if m else 0
                if title is None and level <= 1:
                    title = text
                while sections and sections[-1][0] >= level:
                    sections.pop()
                sections.append((level, text))
                continue
            para_no += 1
            kind = "list" if "List" in style or _LIST_MARK.match(text) else "paragraph"
            b.add(text, kind=kind, section=section(), paragraph=para_no, item=_detect_item(text))
        elif tag == "tbl":
            t = Table(el, d)
            header: str | None = None
            for r_i, row in enumerate(t.rows):
                cells: list[str] = []
                seen: list = []
                for c in row.cells:
                    if any(c._tc is x for x in seen):  # объединённая ячейка возвращается несколько раз
                        continue
                    seen.append(c._tc)
                    cells.append(c.text.strip())
                row_text = "| " + " | ".join(cells) + " |"
                raw.append(row_text)
                if r_i == 0:
                    header = row_text  # первая строка — контекст для остальных строк
                    if _is_header_row(row):
                        continue  # явная шапка — не требование; иначе строка идёт и как блок
                para_no += 1
                b.add(row_text, kind="table_row", section=section(), paragraph=para_no,
                      context=header)
    return Document(str(path), title or path.stem, "docx", "\n".join(raw), b.blocks)


# ---------- точка входа ----------

def read_document(path_str: str) -> Document:
    path = Path(path_str)
    if not path.is_file():
        raise InputFileNotFoundError(path_str)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise UnsupportedFormatError(suffix)
    try:
        if suffix == ".pdf":
            doc = read_pdf(path)
        elif suffix == ".docx":
            doc = read_docx(path)
        else:
            doc = read_markdown(path)
    except AgentError:
        raise
    except Exception as e:  # повреждённый, зашифрованный или переименованный файл
        raise DocumentReadError(path_str, e) from e
    if not doc.blocks:
        raise EmptyDocumentError(path_str)
    return doc
