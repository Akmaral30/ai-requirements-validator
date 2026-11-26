"""Этап 4. Проверка набора требований целиком (ISO 29148 п. 5.2.6, IEEE 830 п. 4.3)."""

from __future__ import annotations

from .check_items import document_context, format_requirements
from .config import Settings
from .criteria import SET_CRITERIA, criteria_for_prompt
from .llm import LLMClient, ask_json, log
from .prompts import render
from .quotes import QuoteIndex
from .readers import Document
from .schemas import Conflict, ConflictsResponse, DroppedFinding, Requirement, SetCheckResponse, SetPropertyResult

CODES = list(SET_CRITERIA)


def _validator(known: set[str]):
    def unknown(ids: list[str]) -> list[str]:
        return [i for i in ids if i not in known]

    def validate(resp: SetCheckResponse) -> list[str]:
        p: list[str] = []
        codes = [x.property for x in resp.properties]
        for code in CODES:
            if codes.count(code) != 1:
                p.append(f"свойство {code} должно быть в properties ровно один раз")
        for x in resp.properties:
            if not x.rationale.strip():
                p.append(f"свойство {x.property}: пустое обоснование (rationale)")
            if x.status == "нарушен" and not x.req_ids:
                p.append(f"свойство {x.property}: при «нарушен» нужен хотя бы один REQ в req_ids")
            if x.status == "нарушен" and not (x.severity and x.fix.strip()):
                p.append(f"свойство {x.property}: при «нарушен» нужны severity и fix")
        for c in resp.conflicts:
            if len(set(c.req_ids)) != 2:
                p.append(f"противоречие {c.req_ids}: нужно ровно два разных REQ")
        for d in resp.duplicates:
            if len(set(d.req_ids)) < 2:
                p.append(f"дубль {d.req_ids}: нужно минимум два REQ")
        for g in resp.gaps:
            if not g.related_req_ids:
                p.append(f"пропуск «{g.description[:40]}»: нужен хотя бы один REQ в related_req_ids")
        for t in resp.undefined_terms:
            if not t.req_ids:
                p.append(f"термин «{t.term}»: нужен хотя бы один REQ")
        for t in resp.terminology:
            if len(t.variants) < 2 or not t.req_ids:
                p.append(f"разнобой {t.variants}: нужно минимум два варианта и хотя бы один REQ")
        ids = ([i for x in resp.properties for i in x.req_ids] + [i for c in resp.conflicts for i in c.req_ids]
               + [i for d in resp.duplicates for i in d.req_ids] + [i for g in resp.gaps for i in g.related_req_ids]
               + [i for t in resp.undefined_terms for i in t.req_ids] + [i for t in resp.terminology for i in t.req_ids])
        bad_ids = sorted(set(unknown(ids)))
        if bad_ids:
            p.append(f"неизвестные REQ-идентификаторы: {', '.join(bad_ids)}; используй только из списка")
        return p

    return validate


def _bad_quotes(resp: SetCheckResponse, index: QuoteIndex) -> list[tuple[str, str]]:
    """(где, цитата) для всех цитат, которых нет в документе."""
    bad: list[tuple[str, str]] = []
    for x in resp.properties:
        if x.status == "нарушен" and x.quote.strip() and not index.contains(x.quote):
            bad.append((f"свойство {x.property}", x.quote))
    for c in resp.conflicts:
        for q in (c.quote_a, c.quote_b):
            if not index.contains(q):
                bad.append((f"противоречие {'/'.join(c.req_ids)}", q))
    for t in resp.undefined_terms:
        if not index.contains_term(t.term):
            bad.append(("неопределённый термин", t.term))
    for t in resp.terminology:
        for v in t.variants:
            if not index.contains_term(v):
                bad.append(("разнобой терминологии", v))
    return bad


def _drop_unconfirmed(resp: SetCheckResponse, index: QuoteIndex) -> tuple[SetCheckResponse, list[DroppedFinding]]:
    dropped: list[DroppedFinding] = []

    def drop(where: str, quote: str) -> None:
        log(f"  ! {where}: цитата не найдена, вывод отброшен")
        dropped.append(DroppedFinding(stage="проверка набора", where=where, quote=quote))

    props: list[SetPropertyResult] = []
    for x in resp.properties:
        if x.status == "нарушен" and x.quote.strip() and not index.contains(x.quote):
            drop(f"свойство «{SET_CRITERIA[x.property][0]}»", x.quote)
            x = x.model_copy(update={"quote": ""})  # вывод о свойстве оставляем, но без неподтверждённой цитаты
        props.append(x)
    conflicts = []
    for c in resp.conflicts:
        if index.contains(c.quote_a) and index.contains(c.quote_b):
            conflicts.append(c)
        else:
            drop(f"противоречие {' и '.join(c.req_ids)}", f"{c.quote_a} / {c.quote_b}")
    terms = []
    for t in resp.undefined_terms:
        if index.contains_term(t.term):
            terms.append(t)
        else:
            drop("неопределённый термин", t.term)
    terminology = []
    for t in resp.terminology:
        ok = [v for v in t.variants if index.contains_term(v)]
        if len(ok) >= 2:
            terminology.append(t.model_copy(update={"variants": ok}))
        else:
            drop("разнобой терминологии", ", ".join(t.variants))
    return resp.model_copy(update={"properties": props, "conflicts": conflicts,
                                   "undefined_terms": terms, "terminology": terminology}), dropped


def _conflict_key(c: Conflict) -> frozenset[str]:
    return frozenset(c.req_ids)


def find_conflicts(
    doc: Document, reqs: list[Requirement], llm: LLMClient, settings: Settings, system: str,
) -> tuple[list[Conflict], list[DroppedFinding]]:
    """Отдельный проход: только поиск противоречий между требованиями."""
    log("Поиск противоречий (отдельный проход)")
    index = QuoteIndex(doc.raw_text)
    known = {r.req_id for r in reqs}
    prompt = render("check_conflicts", title=doc.title,
                    document=document_context(doc, settings.doc_context_chars),
                    requirements=format_requirements(reqs))

    def validate(resp: ConflictsResponse) -> list[str]:
        p = []
        for c in resp.conflicts:
            if len(set(c.req_ids)) != 2:
                p.append(f"противоречие {c.req_ids}: нужно ровно два разных REQ")
            bad = [i for i in c.req_ids if i not in known]
            if bad:
                p.append(f"неизвестные REQ-идентификаторы: {', '.join(bad)}; используй только из списка")
        return p

    def unconfirmed(resp: ConflictsResponse) -> list[Conflict]:
        return [c for c in resp.conflicts if not (index.contains(c.quote_a) and index.contains(c.quote_b))]

    resp = ask_json(llm, prompt, ConflictsResponse, system=system,
                    max_attempts=settings.max_retries, validate=validate)
    for _ in range(settings.quote_retries):
        bad = unconfirmed(resp)
        if not bad:
            break
        log(f"  ! {len(bad)} противоречий с неподтверждёнными цитатами — перезапрашиваю")
        listing = "\n".join(f"- {'/'.join(c.req_ids)}: «{c.quote_a}» / «{c.quote_b}»" for c in bad)
        resp = ask_json(llm, prompt + render("fix_check_quotes", bad=listing), ConflictsResponse,
                        system=system, max_attempts=settings.max_retries, validate=validate)
    dropped = [DroppedFinding(stage="поиск противоречий", where=f"противоречие {' и '.join(c.req_ids)}",
                              quote=f"{c.quote_a} / {c.quote_b}") for c in unconfirmed(resp)]
    for d in dropped:
        log(f"  ! {d.where}: цитата не найдена, вывод отброшен")
    bad_ids = {id(c) for c in unconfirmed(resp)}
    return [c for c in resp.conflicts if id(c) not in bad_ids], dropped


def merge_conflicts(first: list[Conflict], second: list[Conflict]) -> list[Conflict]:
    """Объединить без повторов: одна пара требований — одно противоречие."""
    seen: set[frozenset[str]] = set()
    out: list[Conflict] = []
    for c in first + second:
        key = _conflict_key(c)
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def check_set(
    doc: Document, reqs: list[Requirement], llm: LLMClient, settings: Settings, system: str,
) -> tuple[SetCheckResponse, list[DroppedFinding]]:
    log(f"Проверка набора целиком ({len(reqs)} требований)")
    index = QuoteIndex(doc.raw_text)
    prompt = render("check_set", title=doc.title, criteria=criteria_for_prompt(SET_CRITERIA),
                    document=document_context(doc, settings.doc_context_chars),
                    requirements=format_requirements(reqs))
    validate = _validator({r.req_id for r in reqs})
    resp = ask_json(llm, prompt, SetCheckResponse, system=system,
                    max_attempts=settings.max_retries, validate=validate)
    for _ in range(settings.quote_retries):
        bad = _bad_quotes(resp, index)
        if not bad:
            break
        log(f"  ! {len(bad)} цитат(ы) не найдены дословно — перезапрашиваю")
        listing = "\n".join(f"- {where}: «{q}»" for where, q in bad)
        resp = ask_json(llm, prompt + render("fix_check_quotes", bad=listing), SetCheckResponse,
                        system=system, max_attempts=settings.max_retries, validate=validate)
    resp, dropped = _drop_unconfirmed(resp, index)

    extra, dropped2 = find_conflicts(doc, reqs, llm, settings, system)
    merged = merge_conflicts(resp.conflicts, extra)
    added = len(merged) - len(resp.conflicts)
    if added:
        log(f"  Отдельный проход нашёл ещё противоречий: {added}")
    resp = resp.model_copy(update={"conflicts": merged})
    dropped += dropped2
    order = {c: i for i, c in enumerate(CODES)}
    resp.properties.sort(key=lambda x: order[x.property])
    return resp, dropped
