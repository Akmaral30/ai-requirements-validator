"""Готовые ответы поддельной модели для примера examples/sample_requirements.md."""

from __future__ import annotations

import re

from agent.criteria import ITEM_CRITERIA, SET_CRITERIA
from agent.schemas import Requirement


def make_reqs() -> list[Requirement]:
    data = [
        ("П-2", False, "Максимальная сумма одного перевода — 500 000 ₸.", "Лимит 500 000 ₸"),
        ("П-3", False, "Система должна быстро обрабатывать перевод и показывать удобный экран результата.", "Быстрая обработка"),
        ("П-7", False, "Сумма одного перевода не может превышать 300 000 ₸.", "Лимит 300 000 ₸"),
        ("АГ-01", True, "Перевод должен доходить до бенефициара мгновенно в 100% случаев.", "Мгновенная доставка"),
    ]
    return [
        Requirement(req_id=f"REQ-{i:03d}", doc_id=d, doc_id_assigned=a, quote=q, summary=s,
                    kind="функциональное", location=f"раздел «2. Функциональные требования», п. {d}", block_id=i)
        for i, (d, a, q, s) in enumerate(data, start=1)
    ]


def ok(code: str) -> dict:
    return {"criterion": code, "status": "выполнен", "rationale": "Замечаний нет.",
            "problem_quote": "", "severity": "", "fix": ""}


def bad(code: str, quote: str, severity: str = "критичный", fix: str = "Переформулировать.") -> dict:
    return {"criterion": code, "status": "нарушен", "rationale": f"Проблема в «{quote}».",
            "problem_quote": quote, "severity": severity, "fix": fix}


DEFECTS = {
    "REQ-002": [bad("unambiguous", "быстро обрабатывать", "существенный",
                    "Система обрабатывает перевод не более 3 с в 95% случаев."),
                bad("verifiable", "удобный экран результата", "критичный",
                    "Экран результата показывает сумму, получателя и статус.")],
    "REQ-004": [bad("feasible", "мгновенно в 100% случаев", "критичный",
                    "Перевод зачисляется за 10 с в 99,9% случаев.")],
}


def item_answer(prompt: str) -> dict:
    ids = list(dict.fromkeys(re.findall(r"^### (REQ-\d{3})", prompt, flags=re.M)))
    results = []
    for rid in ids:
        defects = {d["criterion"]: d for d in DEFECTS.get(rid, [])}
        results.append({"req_id": rid, "criteria": [defects.get(c, ok(c)) for c in ITEM_CRITERIA]})
    return {"results": results}


def set_answer(prompt: str = "") -> dict:
    props = []
    for code in SET_CRITERIA:
        if code == "consistent":
            props.append({"property": code, "status": "нарушен", "rationale": "Лимит задан дважды по-разному.",
                          "req_ids": ["REQ-001", "REQ-003"], "quote": "300 000 ₸", "severity": "критичный",
                          "fix": "Оставить один лимит."})
        elif code == "ranked":
            props.append({"property": code, "status": "нарушен", "rationale": "Приоритетов нет.",
                          "req_ids": ["REQ-001"], "quote": "", "severity": "незначительный",
                          "fix": "Добавить колонку «Приоритет»."})
        else:
            props.append({"property": code, "status": "выполнен", "rationale": "Ок.", "req_ids": [],
                          "quote": "", "severity": "", "fix": ""})
    return {
        "properties": props,
        "conflicts": [{"req_ids": ["REQ-001", "REQ-003"], "quote_a": "500 000 ₸", "quote_b": "300 000 ₸",
                       "explanation": "Разный максимум перевода.", "severity": "критичный",
                       "fix": "Указать один максимум."}],
        "duplicates": [],
        "gaps": [{"area": "безопасность", "description": "Не описана аутентификация клиента.",
                  "related_req_ids": ["REQ-001"], "severity": "существенный",
                  "fix": "Добавить требование об аутентификации."}],
        "undefined_terms": [{"term": "VIP-клиентов", "req_ids": ["REQ-002"],
                             "explanation": "Не определено.", "fix": "Дать определение."}],
        "terminology": [{"variants": ["получателя", "бенефициара"], "req_ids": ["REQ-004"],
                         "explanation": "Разные слова.", "fix": "Использовать «получатель»."}],
    }
