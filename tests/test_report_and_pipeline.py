from __future__ import annotations

import re

import pytest

from agent.__main__ import main
from agent.config import Settings
from agent.criteria import ITEM_CRITERIA, SET_CRITERIA
from agent.pipeline import run
from agent.quotes import QuoteIndex
from agent.readers import read_document
from agent.report import build_report
from agent.schemas import CriterionResult, ItemReport, SetCheckResponse
from agent.verdict import summarize
from fakes import FakeLLM, schema_kind
from samples import item_answer, set_answer

SETTINGS = Settings(api_key=None, model="fake", batch_size=3, max_retries=2, quote_retries=1,
                    request_interval_sec=0)

REQUIRED_SECTIONS = [
    "## 1. Паспорт прогона",
    "## 2. Как агент нарезал требования",
    "## 3. Проверка каждого требования",
    "## 4. Проверка всего набора требований",
    "## 5. Сводка",
    "## 6. Итог",
]


def _block_id(prompt: str, marker: str) -> int:
    for m in re.finditer(r"\[B(\d+)\][^\n]*\n(?:Шапка таблицы:[^\n]*\n)?([^\n]*)", prompt):
        if marker in m.group(2):
            return int(m.group(1))
    raise AssertionError(marker)


def full_handler(prompt: str, schema: dict):
    kind = schema_kind(schema)
    if kind == "segment":
        def it(marker, doc_id, quote, summary):
            return {"block_id": _block_id(prompt, marker), "doc_id": doc_id, "quote": quote,
                    "summary": summary, "kind": "функциональное"}
        return {"requirements": [
            it("П-2", "П-2", "Максимальная сумма одного перевода — 500 000 ₸.", "Лимит 500 000 ₸"),
            it("П-3", "П-3", "Система должна быстро обрабатывать перевод и показывать удобный экран результата.",
               "Быстрая обработка"),
            it("П-7", "П-7", "Сумма одного перевода не может превышать 300 000 ₸.", "Лимит 300 000 ₸"),
            it("мгновенно", "", "Перевод должен доходить до бенефициара мгновенно в 100% случаев.",
               "Мгновенная доставка"),
        ]}
    if kind == "items":
        return item_answer(prompt)
    if kind == "set":
        return set_answer(prompt)
    if kind == "conflicts":
        return {"conflicts": [{"req_ids": ["REQ-002", "REQ-004"], "quote_a": "быстро обрабатывать",
                               "quote_b": "мгновенно в 100% случаев", "explanation": "Разная скорость.",
                               "severity": "существенный", "fix": "Указать одно время."},
                              set_answer()["conflicts"][0]]}  # повтор — должен схлопнуться
    raise AssertionError(kind)


@pytest.fixture
def report_text(example_md, tmp_path):
    out = tmp_path / "out" / "report.md"
    run(str(example_md), str(out), llm=FakeLLM(full_handler), settings=SETTINGS)
    return out.read_text(encoding="utf-8")


def test_report_has_all_required_sections(report_text):
    pos = [report_text.find(s) for s in REQUIRED_SECTIONS]
    assert all(p >= 0 for p in pos), [s for s, p in zip(REQUIRED_SECTIONS, pos) if p < 0]
    assert pos == sorted(pos)  # в нужном порядке


def test_passport(report_text):
    passport = report_text.split("\n## 2. ")[0]
    for field in ("Документ", "Дата и время прогона", "Модель", "Версия агента"):
        assert f"| {field} |" in passport
    assert "Перевод по номеру телефона" in passport and "fake-model" in passport
    assert re.search(r"\| Версия агента \| 0\.1\.0 \(", passport)


def test_segmentation_table(report_text):
    table = report_text.split("\n## 2. ")[1].split("\n## 3. ")[0]
    assert "| ID в отчёте | ID в документе | Краткая формулировка |" in table
    assert "| REQ-001 | П-2 | Лимит 500 000 ₸ |" in table
    # присвоенный номер помечен и снабжён цитатой
    row = next(l for l in table.splitlines() if l.startswith("| REQ-004"))
    assert "АГ-01 *(присвоен агентом)*" in row and "«Перевод должен доходить" in row


def test_each_requirement_section(report_text):
    sec = report_text.split("\n## 3. ")[1].split("\n## 4. ")[0]
    for rid in ("REQ-001", "REQ-002", "REQ-003", "REQ-004"):
        assert f"### {rid}" in sec
    for title, _ in ITEM_CRITERIA.values():
        assert f"| {title} |" in sec
    assert "Фрагмент: «удобный экран результата» (раздел «2. Функциональные требования», п. П-3" in sec
    assert "Как исправить: Экран результата показывает сумму" in sec


def test_set_section(report_text):
    sec = report_text.split("\n## 4. ")[1].split("\n## 5. ")[0]
    for title, _ in SET_CRITERIA.values():
        assert f"| {title} |" in sec
    assert "**REQ-001 (П-2), REQ-003 (П-7)** — критичный" in sec
    assert "«500 000 ₸» (раздел «2. Функциональные требования», п. П-2" in sec
    assert "«VIP-клиентов»" in sec and "«получателя» / «бенефициара»" in sec


def test_summary_and_verdict(report_text):
    summ = report_text.split("\n## 5. ")[1].split("\n## 6. ")[0]
    assert "Требований выделено: **4**" in summ
    assert "Нарушений критериев отдельных требований: **3**" in summ
    assert "| Проверяемость | 1 |" in summ
    assert "*Непроверяемые формулировки:*" in summ and "*Противоречивые формулировки:*" in summ
    verdict = report_text.split("\n## 6. ")[1]
    assert "**Можно ли начинать разработку и тестирование: НЕТ.**" in verdict
    first = verdict.split("**Что исправить в первую очередь:**")[1].strip().splitlines()[0]
    assert first.startswith("1. [критичный] REQ-001 (П-2), REQ-003 (П-7) — Противоречие")


def test_every_quote_in_report_exists_in_source(report_text, example_md):
    """Все поля-цитаты (Цитата/Фрагмент/цитата в таблице нарезки) есть в исходнике."""
    idx = QuoteIndex(read_document(str(example_md)).raw_text)
    quotes = re.findall(r"(?:Цитата:\*\* |Фрагменты?: |↔ )«([^«»]+)»", report_text)
    table = report_text.split("\n## 2. ")[1].split("\n## 3. ")[0]
    quotes += re.findall(r"\| «([^«»]+)» \|$", table, flags=re.M)
    assert len(quotes) >= 10
    for q in quotes:
        assert idx.contains(q), q


# ---------- правила итога ----------

def _report(statuses):
    from agent.schemas import Requirement
    req = Requirement(req_id="REQ-001", doc_id="1", doc_id_assigned=False, quote="q", summary="s",
                      kind="k", location="l", block_id=1)
    crit = [CriterionResult(criterion=c, status="выполнен", rationale="ok", problem_quote="", severity="", fix="")
            for c in ITEM_CRITERIA]
    for i, sev in enumerate(statuses):
        crit[i] = CriterionResult(criterion=crit[i].criterion, status="нарушен", rationale="r",
                                  problem_quote="q", severity=sev, fix="f")
    return [ItemReport(requirement=req, criteria=crit)]


def _empty_set():
    return SetCheckResponse(properties=[], conflicts=[], duplicates=[], gaps=[], undefined_terms=[], terminology=[])


@pytest.mark.parametrize("severities, verdict", [
    ([], "да"),
    (["незначительный"], "да"),
    (["существенный", "незначительный"], "да, с оговорками"),
    (["существенный", "критичный"], "нет"),
])
def test_verdict_rules(severities, verdict):
    assert summarize(_report(severities), _empty_set(), 1, 0).verdict == verdict


def test_no_requirements_gives_no(example_md):
    doc = read_document(str(example_md))
    text = build_report(doc, [], [], None, [], model="m", version="v")
    assert all(s in text for s in REQUIRED_SECTIONS)
    assert "НЕТ." in text


# ---------- командная строка ----------

def test_cli_missing_file(capsys):
    assert main(["--input", "нет.pdf", "--output", "r.md"]) == 2
    assert "Файл с требованиями не найден" in capsys.readouterr().err


def test_cli_missing_key(monkeypatch, capsys, example_md, tmp_path):
    import agent.pipeline as pl

    monkeypatch.setattr(pl, "load_settings", lambda: Settings(api_key=None, model="m"))
    assert main(["--input", str(example_md), "--output", str(tmp_path / "r.md")]) == 2
    err = capsys.readouterr().err
    assert "Не найден ключ Gemini API" in err and "GEMINI_API_KEY" in err


# ---------- приоритеты без повторов ----------

def test_priorities_group_by_requirement_and_skip_covered():
    from agent.verdict import Finding, build_priorities

    f = [
        Finding("критичный", "Проверяемость", ["REQ-002"], "p", "fix-проверяемость", scope="требование"),
        Finding("существенный", "Однозначность", ["REQ-002"], "p", "fix-однозначность", scope="требование"),
        Finding("критичный", "Корректность", ["REQ-001"], "p", "fix-корр", scope="требование"),
        Finding("критичный", "Противоречие", ["REQ-001", "REQ-003"], "p", "fix-противоречие", scope="набор"),
        Finding("критичный", "Непротиворечивость", ["REQ-001", "REQ-003"], "p", "fix-свойство", scope="набор"),
        Finding("незначительный", "Соответствие шаблону", ["REQ-004"], "p", "fix", scope="требование"),
    ]
    lines = build_priorities(f)
    assert [(l.category, l.req_ids) for l in lines] == [
        ("Противоречие", ["REQ-001", "REQ-003"]),
        ("Проверяемость, Однозначность", ["REQ-002"]),
    ]
    assert lines[1].fix == "fix-проверяемость"


def test_conflict_pass_in_full_report(report_text):
    sec = report_text.split("\n## 4. ")[1].split("\n## 5. ")[0]
    assert sec.count("— критичный.") + sec.count("— существенный.") >= 2
    assert "**REQ-002 (П-3), REQ-004 (АГ-01)**" in sec
    assert sec.count("**REQ-001 (П-2), REQ-003 (П-7)**") == 1  # повтор схлопнулся
    assert "| Не считались требованиями |" in report_text


def test_author_in_passport(example_md):
    doc = read_document(str(example_md))
    with_author = build_report(doc, [], [], None, [], model="m", version="v", author="Акмарал")
    assert "| Участник | Акмарал |" in with_author.split("\n## 2. ")[0]
    without = build_report(doc, [], [], None, [], model="m", version="v")
    assert "| Участник |" not in without


def test_author_from_env(monkeypatch):
    from agent.config import load_settings

    monkeypatch.setenv("REPORT_AUTHOR", "  Акмарал ")
    assert load_settings().report_author == "Акмарал"
