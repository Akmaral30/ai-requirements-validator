from __future__ import annotations

import copy

import pytest

from agent.check_items import check_items
from agent.check_set import check_set
from agent.config import Settings
from agent.criteria import ITEM_CRITERIA
from agent.errors import LLMError
from agent.readers import read_document
from fakes import FakeLLM
from samples import bad, item_answer, make_reqs, set_answer

SETTINGS = Settings(api_key=None, model="fake", batch_size=2, max_retries=3, quote_retries=1)


@pytest.fixture
def doc(example_md):
    return read_document(str(example_md))


# ---------- проверка каждого требования ----------

def test_items_batched_and_all_criteria(doc):
    llm = FakeLLM(lambda p, s: item_answer(p))
    reports, dropped = check_items(doc, make_reqs(), llm, SETTINGS, system="s")
    assert len(llm.prompts) == 2  # 4 требования пачками по 2
    assert [r.requirement.req_id for r in reports] == ["REQ-001", "REQ-002", "REQ-003", "REQ-004"]
    for r in reports:
        assert [c.criterion for c in r.criteria] == list(ITEM_CRITERIA)
    viol = [c for c in reports[1].criteria if c.status == "нарушен"]
    assert {c.criterion for c in viol} == {"unambiguous", "verifiable"}
    assert not dropped


def test_items_missing_criterion_triggers_retry(doc):
    calls = {"n": 0}

    def handler(p, s):
        calls["n"] += 1
        ans = item_answer(p)
        if calls["n"] == 1:
            ans["results"][0]["criteria"].pop()  # нет одного критерия
        return ans

    llm = FakeLLM(handler)
    check_items(doc, make_reqs()[:2], llm, SETTINGS, system="s")
    assert "нет критериев conforming" in llm.prompts[1]


def test_items_violation_requires_fields(doc):
    def handler(p, s):
        ans = item_answer(p)
        ans["results"][0]["criteria"][0] = {**bad("necessary", "500 000"), "fix": ""}
        return ans

    with pytest.raises(LLMError):
        check_items(doc, make_reqs()[:1], FakeLLM(handler), SETTINGS, system="s")


def test_items_bad_quote_rerequested_then_downgraded(doc):
    def handler(p, s):
        ans = item_answer(p)
        for r in ans["results"]:
            if r["req_id"] == "REQ-001":
                r["criteria"][0] = bad("necessary", "цитаты такой в документе нет")
        return ans

    llm = FakeLLM(handler)
    reports, dropped = check_items(doc, make_reqs()[:2], llm, SETTINGS, system="s")
    assert len(llm.prompts) == 2  # исходный запрос + 1 перезапрос
    assert "НЕ найдены в документе" in llm.prompts[1]
    assert "### REQ-001" in llm.prompts[1].split("Требования для проверки:")[1]
    nec = reports[0].criteria[0]
    assert nec.status == "нельзя оценить" and nec.problem_quote == "" and "отброшен" in nec.rationale
    assert len(dropped) == 1 and dropped[0].where.startswith("REQ-001")


def test_items_quote_fixed_on_rerequest(doc):
    calls = {"n": 0}

    def handler(p, s):
        calls["n"] += 1
        ans = item_answer(p)
        quote = "выдумка" if calls["n"] == 1 else "500 000 ₸"
        ans["results"][0]["criteria"][1] = bad("appropriate", quote)
        return ans

    reports, dropped = check_items(doc, make_reqs()[:1], FakeLLM(handler), SETTINGS, system="s")
    assert reports[0].criteria[1].status == "нарушен"
    assert reports[0].criteria[1].problem_quote == "500 000 ₸"
    assert not dropped


# ---------- проверка набора ----------

def test_set_check_happy_path(doc):
    res, dropped = check_set(doc, make_reqs(), FakeLLM(lambda p, s: set_answer()), SETTINGS, system="s")
    assert len(res.properties) == 8 and res.properties[0].property == "complete"
    assert res.conflicts[0].req_ids == ["REQ-001", "REQ-003"]
    assert not dropped


def test_set_check_rejects_unknown_req_ids(doc):
    answers = [set_answer(), set_answer()]
    answers[0]["gaps"][0]["related_req_ids"] = ["REQ-999"]
    it = iter(answers)
    llm = FakeLLM(lambda p, s: next(it))
    check_set(doc, make_reqs(), llm, SETTINGS, system="s")
    assert "REQ-999" in llm.prompts[1]


def test_set_check_conflict_requires_two_reqs(doc):
    answers = [set_answer(), set_answer()]
    answers[0]["conflicts"][0]["req_ids"] = ["REQ-001"]
    it = iter(answers)
    llm = FakeLLM(lambda p, s: next(it))
    check_set(doc, make_reqs(), llm, SETTINGS, system="s")
    assert "ровно два разных REQ" in llm.prompts[1]


def test_set_check_drops_unconfirmed_quotes(doc):
    ans = set_answer()
    ans["conflicts"][0]["quote_b"] = "лимит 1 000 000 ₸"
    ans["undefined_terms"][0]["term"] = "Платиновый статус"
    llm = FakeLLM(lambda p, s: copy.deepcopy(ans))
    res, dropped = check_set(doc, make_reqs(), llm, SETTINGS, system="s")
    assert len(llm.prompts) == 2  # перезапрос был
    assert res.conflicts == [] and res.undefined_terms == []
    assert {d.where for d in dropped} == {"противоречие REQ-001 и REQ-003", "неопределённый термин"}


def test_items_empty_rationale_is_rejected(doc):
    calls = {"n": 0}

    def handler(p, s):
        calls["n"] += 1
        ans = item_answer(p)
        if calls["n"] == 1:
            ans["results"][0]["criteria"][0]["rationale"] = ""
        return ans

    llm = FakeLLM(handler)
    check_items(doc, make_reqs()[:1], llm, SETTINGS, system="s")
    assert "пустое обоснование" in llm.prompts[1]
