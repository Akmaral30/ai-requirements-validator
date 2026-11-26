from __future__ import annotations

import re

from agent.config import Settings
from agent.readers import read_document
from agent.segment import chunk_blocks, segment
from fakes import FakeLLM

SETTINGS = Settings(api_key=None, model="fake", max_retries=3, quote_retries=1,
                    segment_chunk_chars=100_000)


def _block_id(prompt: str, marker: str) -> int:
    """Номер блока [B…], в тексте которого есть marker (как его видит модель)."""
    for m in re.finditer(r"\[B(\d+)\][^\n]*\n(?:Шапка таблицы:[^\n]*\n)?([^\n]*)", prompt):
        if marker in m.group(2):
            return int(m.group(1))
    raise AssertionError(f"нет блока с «{marker}»")


def _item(bid, doc_id, quote, summary="кратко", kind="функциональное"):
    return {"block_id": bid, "doc_id": doc_id, "quote": quote, "summary": summary, "kind": kind}


def test_segment_assigns_ids_and_marks_unnumbered(example_md):
    doc = read_document(str(example_md))

    def handler(prompt, schema):
        return {"requirements": [
            _item(_block_id(prompt, "П-7"), "П-7", "Сумма одного перевода не может превышать 300 000 ₸."),
            _item(_block_id(prompt, "П-2"), "П-2", "Максимальная сумма одного перевода — 500 000 ₸."),
            _item(_block_id(prompt, "мгновенно"), "", "Перевод должен доходить до бенефициара мгновенно в 100% случаев.",
                  kind="нефункциональное"),
        ]}

    reqs, dropped = segment(doc, FakeLLM(handler), SETTINGS, system="s")
    assert not dropped
    # номера REQ по порядку документа, а не по порядку ответа модели
    assert [r.req_id for r in reqs] == ["REQ-001", "REQ-002", "REQ-003"]
    assert [r.doc_id for r in reqs] == ["П-2", "П-7", "АГ-01"]
    assert [r.doc_id_assigned for r in reqs] == [False, False, True]
    assert "3. Нефункциональные требования" in reqs[2].location


def test_segment_rerequests_bad_quote_then_accepts(example_md):
    doc = read_document(str(example_md))
    calls = {"n": 0}

    def handler(prompt, schema):
        calls["n"] += 1
        bid = _block_id(prompt, "П-1")
        if calls["n"] == 1:
            return {"requirements": [_item(bid, "П-1", "Клиент указывает телефон и сумму")]}  # пересказ
        assert "НЕ найдены в документе" in prompt
        return {"requirements": [_item(bid, "П-1", "Клиент вводит номер телефона получателя и сумму перевода в тенге.")]}

    reqs, dropped = segment(doc, FakeLLM(handler), SETTINGS, system="s")
    assert calls["n"] == 2
    assert len(reqs) == 1 and not dropped
    assert reqs[0].quote.startswith("Клиент вводит")


def test_segment_drops_quote_that_never_matches(example_md):
    doc = read_document(str(example_md))

    def handler(prompt, schema):
        bid = _block_id(prompt, "П-1")
        return {"requirements": [
            _item(bid, "П-1", "Клиент вводит номер телефона получателя"),
            _item(bid, "П-1", "Выдуманное требование, которого нет в тексте"),
        ]}

    llm = FakeLLM(handler)
    reqs, dropped = segment(doc, llm, SETTINGS, system="s")
    assert len(reqs) == 1
    assert len(dropped) == 1 and dropped[0].stage == "нарезка"
    assert len(llm.prompts) == 1 + SETTINGS.quote_retries


def test_segment_moves_quote_to_correct_block(example_md):
    doc = read_document(str(example_md))

    def handler(prompt, schema):
        wrong = _block_id(prompt, "П-1")
        return {"requirements": [_item(wrong, "П-5", "Перевод подтверждается одноразовым кодом из SMS.")]}

    reqs, _ = segment(doc, FakeLLM(handler), SETTINGS, system="s")
    assert reqs[0].doc_id == "П-5"
    assert "п. П-5" in reqs[0].location


def test_segment_rejects_foreign_block_id(example_md):
    doc = read_document(str(example_md))
    answers = iter([
        {"requirements": [_item(9999, "", "Клиент вводит номер телефона получателя")]},
        {"requirements": []},
    ])
    llm = FakeLLM(lambda p, s: next(answers))
    reqs, _ = segment(doc, llm, SETTINGS, system="s")
    assert reqs == [] and "block_id 9999" in llm.prompts[1]


def test_chunking_splits_long_documents(example_md):
    doc = read_document(str(example_md))
    chunks = chunk_blocks(doc.blocks, 400)
    assert len(chunks) > 1
    assert [b.id for c in chunks for b in c] == [b.id for b in doc.blocks]


# ---------- регрессии по итогам ревью ----------

def test_segment_rejects_doc_id_that_only_contains_real_number(tmp_path):
    f = tmp_path / "r.md"
    f.write_text("## Логика\n1. Проверить сессию.\n2. Проверить карту.\n", encoding="utf-8")
    doc = read_document(str(f))

    def handler(prompt, schema):
        return {"requirements": [_item(_block_id(prompt, "сессию"), "Ф-10", "Проверить сессию."),
                                 _item(_block_id(prompt, "карту"), "п. 2", "Проверить карту.")]}

    reqs, _ = segment(doc, FakeLLM(handler), SETTINGS, system="s")
    assert [r.doc_id for r in reqs] == ["п. 1", "п. 2"]


def test_segment_orders_quotes_with_ellipsis(tmp_path):
    f = tmp_path / "r.md"
    f.write_text("Система хранит журнал. Система шифрует данные и отправляет SMS клиенту.\n", encoding="utf-8")
    doc = read_document(str(f))

    def handler(prompt, schema):
        return {"requirements": [_item(1, "", "Система шифрует … SMS клиенту."),
                                 _item(1, "", "Система хранит журнал.")]}

    reqs, _ = segment(doc, FakeLLM(handler), SETTINGS, system="s")
    assert [r.quote for r in reqs] == ["Система хранит журнал.", "Система шифрует … SMS клиенту."]


def test_segment_strips_pdf_bullet_from_quote(example_pdf):
    doc = read_document(str(example_pdf))

    def handler(prompt, schema):
        return {"requirements": [_item(_block_id(prompt, "П-5"), "П-5", "• П-5. Перевод подтверждается одноразовым кодом из SMS.")]}

    reqs, _ = segment(doc, FakeLLM(handler), SETTINGS, system="s")
    assert reqs[0].quote == "П-5. Перевод подтверждается одноразовым кодом из SMS."


def test_template_checklist_rows_are_skipped(tmp_path):
    from agent.segment import is_template_row

    f = tmp_path / "r.md"
    f.write_text(
        "## Ревью\n\n| Проверка | Создано | Проверено | Примечания |\n| :--- | :--- | :--- | :--- |\n"
        "| Требование можно протестировать | Да / Нет | Да / Нет | |\n"
        "| Есть схема отката | Да / Нет / Не требуется | Да / Нет / Не требуется | При невозможности — скрыть |\n"
        "| | | | |\n"
        "| `amount` | integer | Да | Порог в тенге |\n", encoding="utf-8")
    doc = read_document(str(f))
    assert [is_template_row(b) for b in doc.blocks] == [True, True, True, False]

    seen = []

    def handler(prompt, schema):
        seen.append(prompt)
        return {"requirements": []}

    segment(doc, FakeLLM(handler), SETTINGS, system="s")
    assert "amount" in seen[0] and "Есть схема отката" not in seen[0]
