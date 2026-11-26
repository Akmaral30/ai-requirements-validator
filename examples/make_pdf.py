"""Собирает PDF-версию примера: python examples/make_pdf.py

Нужен шрифт с кириллицей (DejaVu Sans). Путь можно задать переменной FONT_PATH.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

from fpdf import FPDF

HERE = Path(__file__).resolve().parent
FONT_CANDIDATES = [
    os.getenv("FONT_PATH", ""),
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "C:/Windows/Fonts/arial.ttf",
]


def find_font() -> str:
    for f in FONT_CANDIDATES:
        if f and Path(f).is_file():
            return f
    sys.exit("Не найден шрифт с кириллицей. Укажите путь в переменной FONT_PATH.")


def md_to_pdf(md_path: Path, pdf_path: Path, font: str) -> None:
    pdf = FPDF()
    pdf.add_font("Main", "", font)
    first = md_path.read_text(encoding="utf-8").splitlines()[0].lstrip("# ").strip()
    pdf.set_title(first)
    pdf.add_page()
    for raw in md_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if re.match(r"^\|\s*:?-", line):
            continue
        line = re.sub(r"\*\*|`", "", line)
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            pdf.set_font("Main", size=16 if level == 1 else 13)
            pdf.ln(3)
            pdf.multi_cell(0, 8, line.lstrip("# "), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
            continue
        pdf.set_font("Main", size=11)
        if not line:
            pdf.ln(3)
            continue
        if line.startswith("* "):
            line = "• " + line[2:]
        pdf.multi_cell(0, 6, line, new_x="LMARGIN", new_y="NEXT")
    pdf.output(str(pdf_path))


if __name__ == "__main__":
    md_to_pdf(HERE / "sample_requirements.md", HERE / "sample_requirements.pdf", find_font())
    print("Готово:", HERE / "sample_requirements.pdf")
