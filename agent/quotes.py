"""Проверка цитат: каждая цитата от модели должна дословно находиться в документе.

«Дословно» с разумной терпимостью к оформлению: не учитываются разметка
Markdown (**, `, |), вид кавычек и тире, «ё/е», неразрывные пробелы, переносы
строк и регистр. Многоточие внутри цитаты («начало … конец») допускается:
тогда все части должны идти в тексте по порядку.
"""

from __future__ import annotations

import re
import unicodedata

_QUOTES = str.maketrans({c: '"' for c in "«»„“”‟″"} | {c: "'" for c in "‘’‚‛′"})
_DASHES = str.maketrans({c: "-" for c in "‐‑‒–—―−"})
_MARKUP = re.compile(r"\*\*|__|`")
_PIPE = re.compile(r"\|")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?)\]»])")
_SPACE_AFTER_OPEN = re.compile(r"([(\[«])\s+")
_SPACES = re.compile(r"\s+")
_ELLIPSIS = re.compile(r"\s*(?:…|\.\.\.)\s*")
_EDGE = " .,;:!?\"'()[]-•*"

MIN_QUOTE_LEN = 3
MIN_TERM_LEN = 2  # аббревиатуры «БД», «ЛК», «ID»


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_QUOTES).translate(_DASHES)
    text = text.replace("ё", "е").replace("Ё", "Е")
    text = _MARKUP.sub("", text)  # разметку убираем без следа…
    text = _PIPE.sub(" ", text)  # …а границы ячеек таблицы — это пробел
    text = _SPACES.sub(" ", text)
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    text = _SPACE_AFTER_OPEN.sub(r"\1", text)
    return text.strip().casefold()


class QuoteIndex:
    def __init__(self, source_text: str) -> None:
        self.norm = normalize(source_text)

    def contains(self, quote: str) -> bool:
        if not quote or not quote.strip():
            return False
        parts = [normalize(p).strip(_EDGE) for p in _ELLIPSIS.split(quote)]
        parts = [p for p in parts if p]
        if not parts or sum(len(p) for p in parts) < MIN_QUOTE_LEN:
            return False
        if self._in_order(parts):
            return True
        # модель иногда склеивает два фрагмента через « / »: каждый должен быть в тексте, по порядку
        if " / " in quote:
            pieces = [normalize(x).strip(_EDGE) for x in _ELLIPSIS.split(quote.replace(" / ", " … "))]
            pieces = [x for x in pieces if x]
            return len(pieces) > 1 and all(len(x) >= MIN_QUOTE_LEN for x in pieces) and self._in_order(pieces)
        return False

    def contains_term(self, term: str) -> bool:
        """Термин или аббревиатура: допускаются 2 символа, но только как отдельное слово."""
        t = normalize(term or "").strip(_EDGE)
        if len(t) < MIN_TERM_LEN:
            return False
        if len(t) < MIN_QUOTE_LEN:
            return re.search(rf"(?<!\w){re.escape(t)}(?!\w)", self.norm) is not None
        return self.contains(term)

    def _in_order(self, parts: list[str]) -> bool:
        pos = 0
        for part in parts:
            found = self.norm.find(part, pos)
            if found < 0:
                return False
            pos = found + len(part)
        return True
