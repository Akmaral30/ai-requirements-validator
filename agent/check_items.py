"""Этап 3. Проверка каждого требования по ISO/IEC/IEEE 29148:2018, п. 5.2.5."""

from __future__ import annotations

from .config import Settings
from .criteria import ITEM_CRITERIA, criteria_for_prompt
from .llm import LLMClient, ask_json, log
from .prompts import render
from .quotes import QuoteIndex
from .readers import Document
from .schemas import CriterionResult, DroppedFinding, ItemCheckResponse, ItemReport, Requirement

CODES = list(ITEM_CRITERIA)


def format_requirements(reqs: list[Requirement]) -> str:
    out = []
    for r in reqs:
        num = f"{r.doc_id} (номер присвоен агентом, в документе номера нет)" if r.doc_id_assigned else r.doc_id
        out.append(f"### {r.req_id}\nВ документе: {num}; место: {r.location}; тип: {r.kind}\n"
                   f"Цитата: «{r.quote}»")
    return "\n\n".join(out)


def document_context(doc: Document, limit: int) -> str:
    text = doc.raw_text
    if limit and len(text) > limit:
        return text[:limit] + "\n[… документ обрезан по длине …]"
    return text


def _validator(batch: list[Requirement]):
    expected = [r.req_id for r in batch]

    def validate(resp: ItemCheckResponse) -> list[str]:
        problems: list[str] = []
        got = [r.req_id for r in resp.results]
        for rid in expected:
            if got.count(rid) != 1:
                problems.append(f"{rid} должен встречаться в results ровно один раз (сейчас {got.count(rid)})")
        for rid in set(got) - set(expected):
            problems.append(f"{rid} нет в списке требований для проверки")
        for res in resp.results:
            codes = [c.criterion for c in res.criteria]
            missing = [c for c in CODES if c not in codes]
            dup = sorted({c for c in codes if codes.count(c) > 1})
            if missing:
                problems.append(f"{res.req_id}: нет критериев {', '.join(missing)}")
            if dup:
                problems.append(f"{res.req_id}: критерии повторяются: {', '.join(dup)}")
            empty = [c.criterion for c in res.criteria if not c.rationale.strip()]
            if empty:
                problems.append(f"{res.req_id}: пустое обоснование (rationale) у критериев {', '.join(empty)} — "
                                "обоснование нужно для каждого критерия, в том числе «выполнен»")
            for c in res.criteria:
                if c.status == "нарушен" and not (c.problem_quote.strip() and c.severity and c.fix.strip()):
                    problems.append(f"{res.req_id}/{c.criterion}: при «нарушен» нужны problem_quote, severity и fix")
        return problems

    return validate


# Нарушение оформления (нет номера, не та конструкция) не мешает разработке и тестированию,
# поэтому выше «незначительного» его не поднимаем, что бы ни ответила модель.
MAX_SEVERITY = {"conforming": "незначительный"}


def _clean(c: CriterionResult) -> CriterionResult:
    if c.status != "нарушен":
        return c.model_copy(update={"problem_quote": "", "severity": "", "fix": ""})
    cap = MAX_SEVERITY.get(c.criterion)
    if cap and c.severity != cap:
        return c.model_copy(update={"severity": cap})
    return c


def _ordered(criteria: list[CriterionResult]) -> list[CriterionResult]:
    by_code = {c.criterion: c for c in criteria}
    return [_clean(by_code[code]) for code in CODES]


def check_items(
    doc: Document, reqs: list[Requirement], llm: LLMClient, settings: Settings, system: str,
) -> tuple[list[ItemReport], list[DroppedFinding]]:
    index = QuoteIndex(doc.raw_text)
    context = document_context(doc, settings.doc_context_chars)
    criteria_text = criteria_for_prompt(ITEM_CRITERIA)
    reports: list[ItemReport] = []
    dropped: list[DroppedFinding] = []

    batches = [reqs[i:i + settings.batch_size] for i in range(0, len(reqs), settings.batch_size)]
    for n, batch in enumerate(batches, start=1):
        log(f"Проверка требований: пачка {n}/{len(batches)} ({batch[0].req_id}–{batch[-1].req_id})")
        prompt = render("check_item", title=doc.title, criteria=criteria_text,
                        document=context, requirements=format_requirements(batch))
        validate = _validator(batch)
        resp = ask_json(llm, prompt, ItemCheckResponse, system=system,
                        max_attempts=settings.max_retries, validate=validate)
        results = {r.req_id: _ordered(r.criteria) for r in resp.results}

        for attempt in range(settings.quote_retries + 1):
            bad = [(rid, c) for rid, crit in results.items() for c in crit
                   if c.status == "нарушен" and not index.contains(c.problem_quote)]
            if not bad:
                break
            if attempt == settings.quote_retries:
                for rid, c in bad:
                    log(f"  ! {rid}/{c.criterion}: цитата не найдена, вывод отброшен")
                    dropped.append(DroppedFinding(stage="проверка требований",
                                                  where=f"{rid}, {ITEM_CRITERIA[c.criterion][0]}",
                                                  quote=c.problem_quote))
                    results[rid] = [
                        x if x is not c else CriterionResult(
                            criterion=c.criterion, status="нельзя оценить",
                            rationale=(f"Вывод модели о нарушении отброшен: приведённая цитата не найдена "
                                       f"в документе дословно. Исходное обоснование: {c.rationale}"),
                            problem_quote="", severity="", fix="")
                        for x in results[rid]
                    ]
                break
            log(f"  ! {len(bad)} цитат(ы) не найдены дословно — перезапрашиваю")
            affected = sorted({rid for rid, _ in bad})
            sub = [r for r in batch if r.req_id in affected]
            listing = "\n".join(f"- {rid}, критерий {c.criterion}: «{c.problem_quote}»" for rid, c in bad)
            sub_prompt = render("check_item", title=doc.title, criteria=criteria_text, document=context,
                                requirements=format_requirements(sub)) + render("fix_check_quotes", bad=listing)
            sub_resp = ask_json(llm, sub_prompt, ItemCheckResponse, system=system,
                                max_attempts=settings.max_retries, validate=_validator(sub))
            for r in sub_resp.results:
                results[r.req_id] = _ordered(r.criteria)

        for r in batch:
            reports.append(ItemReport(requirement=r, criteria=results[r.req_id]))
    return reports, dropped
