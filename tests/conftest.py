from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

EXAMPLE_MD = ROOT / "examples" / "sample_requirements.md"
FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")


@pytest.fixture
def example_md() -> Path:
    return EXAMPLE_MD


@pytest.fixture
def example_pdf(tmp_path: Path) -> Path:
    if not FONT.is_file():
        pytest.skip("нет шрифта DejaVuSans для сборки PDF")
    sys.path.insert(0, str(ROOT / "examples"))
    from make_pdf import md_to_pdf

    out = tmp_path / "sample.pdf"
    md_to_pdf(EXAMPLE_MD, out, str(FONT))
    return out
