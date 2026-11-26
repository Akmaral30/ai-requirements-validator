from __future__ import annotations

import pytest

from agent.errors import InputFileNotFoundError, PdfNoTextLayerError, UnsupportedFormatError
from agent.readers import parse_markdown, read_document


def test_markdown_blocks_keep_location(example_md):
    doc = read_document(str(example_md))
    assert doc.title == "Перевод по номеру телефона"
    p2 = next(b for b in doc.blocks if b.item == "П-2")
    assert p2.kind == "list"
    assert p2.section == "2. Функциональные требования"
    assert p2.line == 12
    assert "500 000" in p2.text
    assert "п. П-2" in p2.location() and "строка 12" in p2.location()


def test_markdown_unnumbered_paragraphs_have_no_item(example_md):
    doc = read_document(str(example_md))
    nfr = [b for b in doc.blocks if b.section.startswith("3.")]
    assert len(nfr) == 2
    assert all(b.item is None for b in nfr)


def test_markdown_table_rows_have_header_context(example_md):
    doc = read_document(str(example_md))
    rows = [b for b in doc.blocks if b.kind == "table_row"]
    assert len(rows) == 1  # шапка и разделитель — не требования
    assert rows[0].context.startswith("| Условие")


def test_code_block_and_ordered_list():
    text = "# Док\n\n## Логика\n1. Проверить сессию.\n2. Проверить карту.\n\n```json\n{\"a\":1}\n```\n"
    _, blocks = parse_markdown(text)
    assert [b.item for b in blocks[:2]] == ["1", "2"]
    assert blocks[2].kind == "code" and blocks[2].text == '{"a":1}'


def test_txt_is_read_like_markdown(tmp_path):
    f = tmp_path / "r.txt"
    f.write_text("Система хранит журнал операций.\n\nСистема шифрует данные.\n", encoding="utf-8")
    doc = read_document(str(f))
    assert [b.line for b in doc.blocks] == [1, 3]


def test_docx_paragraphs_headings_tables(tmp_path):
    import docx

    d = docx.Document()
    d.add_heading("Требования", level=1)
    d.add_heading("Функции", level=2)
    d.add_paragraph("Ф-1. Клиент задаёт порог.")
    t = d.add_table(rows=2, cols=2)
    t.cell(0, 0).text, t.cell(0, 1).text = "Поле", "Формат"
    t.cell(1, 0).text, t.cell(1, 1).text = "amount", "integer"
    path = tmp_path / "r.docx"
    d.save(path)

    doc = read_document(str(path))
    assert doc.title == "Требования"
    f1 = doc.blocks[0]
    assert f1.item == "Ф-1" and f1.section == "Требования › Функции" and f1.paragraph == 1
    # шапка не помечена как заголовок — сохраняется и как блок, и как контекст
    assert doc.blocks[1].text == "| Поле | Формат |"
    row = doc.blocks[2]
    assert row.kind == "table_row" and row.text == "| amount | integer |"
    assert row.context == "| Поле | Формат |"
    assert row.text in doc.raw_text


def test_pdf_has_page_numbers(example_pdf):
    doc = read_document(str(example_pdf))
    assert all(b.page is not None for b in doc.blocks)
    p7 = next(b for b in doc.blocks if b.item == "П-7")
    assert "300 000" in p7.text
    assert p7.section == "2. Функциональные требования"
    assert "стр. 1" in p7.location()


def test_pdf_without_text_layer(tmp_path):
    from fpdf import FPDF

    pdf = FPDF()
    pdf.add_page()
    pdf.rect(10, 10, 50, 50)  # только графика, текста нет
    path = tmp_path / "scan.pdf"
    pdf.output(str(path))
    with pytest.raises(PdfNoTextLayerError, match="нет текстового слоя"):
        read_document(str(path))


def test_missing_file_message():
    with pytest.raises(InputFileNotFoundError, match="не найден"):
        read_document("нет/такого/файла.pdf")


def test_unsupported_format(tmp_path):
    f = tmp_path / "a.xlsx"
    f.write_bytes(b"x")
    with pytest.raises(UnsupportedFormatError, match="не поддерживается"):
        read_document(str(f))


# ---------- регрессии по итогам ревью ----------

def _docx_table(tmp_path, rows, bold_header=False, merge=None):
    import docx

    d = docx.Document()
    t = d.add_table(rows=len(rows), cols=len(rows[0]))
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.text = ""
            run = cell.paragraphs[0].add_run(val)
            run.bold = bold_header and i == 0
    if merge:
        a, b = merge
        t.cell(*a).merge(t.cell(*b))
    path = tmp_path / "t.docx"
    d.save(path)
    return read_document(str(path))


def test_docx_table_without_header_keeps_first_row(tmp_path):
    doc = _docx_table(tmp_path, [["Ф-1", "Система хранит журнал."], ["Ф-2", "Система шифрует данные."]])
    assert [b.text for b in doc.blocks] == ["| Ф-1 | Система хранит журнал. |", "| Ф-2 | Система шифрует данные. |"]


def test_docx_bold_header_is_context_only(tmp_path):
    doc = _docx_table(tmp_path, [["Поле", "Обязательное"], ["email", "Да"]], bold_header=True)
    assert [b.text for b in doc.blocks] == ["| email | Да |"]
    assert doc.blocks[0].context == "| Поле | Обязательное |"


def test_docx_equal_adjacent_cells_not_merged(tmp_path):
    doc = _docx_table(tmp_path, [["Поле", "Обязательное", "Уникальное"], ["email", "Да", "Да"]], bold_header=True)
    assert doc.blocks[0].text == "| email | Да | Да |"


def test_docx_really_merged_cells_counted_once(tmp_path):
    doc = _docx_table(tmp_path, [["Поле", "Описание", "x"], ["email", "Адрес", "x"]],
                      bold_header=True, merge=((1, 1), (1, 2)))
    assert doc.blocks[0].text.count("|") == 3  # email | Адрес…


def test_pdf_wrapped_numbered_item_is_not_heading():
    from agent.readers import _is_pdf_heading

    assert _is_pdf_heading("1. Общие сведения", "Функция позволяет")
    assert _is_pdf_heading("2.3 Ограничения")
    assert not _is_pdf_heading("3. Система должна отправлять уведомление", "пользователю в течение минуты.")
    assert not _is_pdf_heading("3. Уведомление клиенту", "отправляется после оплаты.")
    assert not _is_pdf_heading("100 запросов в секунду должна выдерживать система")


def _pdf_with_lines(tmp_path, lines, title=None):
    from fpdf import FPDF
    from conftest import FONT

    if not FONT.is_file():
        pytest.skip("нет шрифта DejaVuSans")
    pdf = FPDF()
    pdf.add_font("Main", "", str(FONT))
    pdf.set_font("Main", size=11)
    if title:
        pdf.set_title(title)
    pdf.add_page()
    for line in lines:
        pdf.cell(0, 6, line, new_x="LMARGIN", new_y="NEXT")
    path = tmp_path / "x.pdf"
    pdf.output(str(path))
    return read_document(str(path))


def test_pdf_first_requirement_not_eaten_as_title(tmp_path):
    doc = _pdf_with_lines(tmp_path, ["Ф-1. Система должна хранить журнал операций.",
                                     "Ф-2. Система должна шифровать данные."])
    assert doc.title == "x"
    assert [b.item for b in doc.blocks] == ["Ф-1", "Ф-2"]


def test_pdf_wrapped_item_stays_in_blocks(tmp_path):
    doc = _pdf_with_lines(tmp_path, ["Требования", "1. Общие сведения", "Текст раздела.",
                                     "3. Система должна отправлять уведомление",
                                     "пользователю в течение минуты."])
    assert doc.title == "Требования"
    b = next(b for b in doc.blocks if b.item == "3")
    assert b.text == "3. Система должна отправлять уведомление пользователю в течение минуты."
    assert b.section == "1. Общие сведения"


def test_txt_in_cp1251(tmp_path):
    f = tmp_path / "r.txt"
    f.write_bytes("Система хранит журнал операций.".encode("cp1251"))
    assert read_document(str(f)).blocks[0].text == "Система хранит журнал операций."


def test_broken_docx_and_pdf_give_friendly_error(tmp_path):
    from agent.errors import DocumentReadError

    for name in ("fake.docx", "fake.pdf"):
        f = tmp_path / name
        f.write_bytes(b"this is not a real file")
        with pytest.raises(DocumentReadError, match="Не удалось прочитать документ"):
            read_document(str(f))
