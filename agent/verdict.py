"""Сводка, итог и приоритеты. Считается кодом по правилам, без LLM.

Правила итога:
* есть хотя бы один критичный дефект → «нет»;
* критичных нет, есть существенные → «да, с оговорками»;
* иначе → «да».
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .criteria import ITEM_CRITERIA, SET_CRITERIA, SEVERITIES, SEVERITY_RANK
from .schemas import ItemReport, SetCheckResponse

# Серьёзность для находок, у которых модель её не указывает
DUPLICATE_SEVERITY = "существенный"
TERM_SEVERITY = "существенный"
TERMINOLOGY_SEVERITY = "незначительный"

# Порядок важности категорий при одинаковой серьёзности (меньше — раньше)
CATEGORY_WEIGHT = {
    "Противоречие": 0, "Проверяемость": 1, "Полнота": 2, "Однозначность": 3, "Корректность": 4,
    "Осуществимость": 5, "Пропуск": 6, "Единичность": 7, "Необходимость": 8, "Уместность": 9,
    "Неопределённый термин": 10, "Дубль": 11, "Разнобой в терминологии": 12, "Соответствие шаблону": 13,
}
SET_WEIGHT = 14


@dataclass
class Finding:
    severity: str
    category: str
    req_ids: list[str]
    problem: str
    fix: str
    quotes: list[str] = field(default_factory=list)
    scope: str = "требование"  # требование | набор
    group: str = "прочие"  # непроверяемые | противоречивые | неполные | прочие


@dataclass
class Summary:
    total_requirements: int
    assigned_ids: int
    item_violations: int
    by_criterion: dict[str, int]
    not_assessable: int
    set_findings: int
    by_severity: dict[str, int]
    critical: dict[str, list[Finding]]
    verdict: str
    verdict_reason: str
    priorities: list[Finding] = field(default_factory=list)
    priorities_total: int = 0


def collect_findings(items: list[ItemReport], set_res: SetCheckResponse | None) -> list[Finding]:
    out: list[Finding] = []
    for rep in items:
        rid = rep.requirement.req_id
        for c in rep.criteria:
            if c.status != "нарушен":
                continue
            group = {"verifiable": "непроверяемые", "complete": "неполные"}.get(c.criterion, "прочие")
            out.append(Finding(c.severity or "существенный", ITEM_CRITERIA[c.criterion][0], [rid],
                               c.rationale, c.fix, [c.problem_quote], "требование", group))
    if set_res is None:
        return out
    for x in set_res.conflicts:
        out.append(Finding(x.severity, "Противоречие", list(x.req_ids), x.explanation, x.fix,
                           [x.quote_a, x.quote_b], "набор", "противоречивые"))
    for x in set_res.duplicates:
        out.append(Finding(DUPLICATE_SEVERITY, "Дубль", list(x.req_ids), x.explanation, x.fix, [], "набор"))
    for x in set_res.gaps:
        out.append(Finding(x.severity, "Пропуск", list(x.related_req_ids), f"{x.area.capitalize()}: {x.description}",
                           x.fix, [], "набор", "неполные"))
    for x in set_res.undefined_terms:
        out.append(Finding(TERM_SEVERITY, "Неопределённый термин", list(x.req_ids),
                           f"{x.explanation}", x.fix, [x.term], "набор"))
    for x in set_res.terminology:
        out.append(Finding(TERMINOLOGY_SEVERITY, "Разнобой в терминологии", list(x.req_ids),
                           x.explanation, x.fix, list(x.variants), "набор"))
    for p in set_res.properties:
        if p.status == "нарушен":
            group = {"consistent": "противоречивые", "complete": "неполные",
                     "validatable": "непроверяемые"}.get(p.property, "прочие")
            out.append(Finding(p.severity or "существенный", SET_CRITERIA[p.property][0], list(p.req_ids),
                               p.rationale, p.fix, [p.quote] if p.quote else [], "набор", group))
    return out


def _sort_key(f: Finding) -> tuple:
    return (SEVERITY_RANK.get(f.severity, 9), CATEGORY_WEIGHT.get(f.category, SET_WEIGHT),
            min(f.req_ids) if f.req_ids else "REQ-999")


def build_priorities(findings: list[Finding]) -> list[Finding]:
    """Список «что исправить» без повторов одного и того же дефекта.

    * Нарушения критериев одного требования — одна строка со всеми критериями.
    * «Корректность» требования, входящего в найденное противоречие, уже покрыта строкой противоречия.
    * Вывод о свойстве набора не повторяется, если все его требования уже есть в списке.
    """
    important = [f for f in findings if f.severity != "незначительный"]
    in_conflict = {r for f in important if f.category == "Противоречие" for r in f.req_ids}
    lines: list[Finding] = []

    by_req: dict[str, list[Finding]] = {}
    for f in important:
        if f.scope == "требование":
            by_req.setdefault(f.req_ids[0], []).append(f)
    for rid, group in by_req.items():
        if rid in in_conflict:
            group = [f for f in group if f.category != "Корректность"]
        if not group:
            continue
        group.sort(key=_sort_key)
        top = group[0]
        lines.append(Finding(top.severity, ", ".join(f.category for f in group), [rid],
                             top.problem, top.fix, top.quotes, "требование", top.group))

    set_titles = {title for title, _ in SET_CRITERIA.values()}
    specific = [f for f in important if f.scope == "набор" and f.category not in set_titles]
    lines.extend(specific)
    covered = {r for f in lines for r in f.req_ids}
    for f in important:
        if f.scope == "набор" and f.category in set_titles and not set(f.req_ids) <= covered:
            lines.append(f)
            covered |= set(f.req_ids)

    def key(f: Finding) -> tuple:
        first = f.category.split(", ")[0]
        return (SEVERITY_RANK.get(f.severity, 9), CATEGORY_WEIGHT.get(first, SET_WEIGHT),
                min(f.req_ids) if f.req_ids else "REQ-999")

    return sorted(lines, key=key)


def summarize(items: list[ItemReport], set_res: SetCheckResponse | None,
              total_requirements: int, assigned_ids: int, max_priorities: int = 15) -> Summary:
    findings = collect_findings(items, set_res)
    by_criterion = {title: 0 for title, _ in ITEM_CRITERIA.values()}
    not_assessable = 0
    for rep in items:
        for c in rep.criteria:
            if c.status == "нарушен":
                by_criterion[ITEM_CRITERIA[c.criterion][0]] += 1
            elif c.status == "нельзя оценить":
                not_assessable += 1
    sev = Counter(f.severity for f in findings)
    by_severity = {s: sev.get(s, 0) for s in SEVERITIES}

    critical: dict[str, list[Finding]] = {"непроверяемые": [], "противоречивые": [], "неполные": [], "прочие": []}
    for f in sorted(findings, key=_sort_key):
        if f.severity == "критичный" or (f.group != "прочие" and f.severity == "существенный"):
            critical[f.group].append(f)

    if total_requirements == 0:
        verdict, reason = "нет", "В документе не удалось выделить ни одного требования."
    elif by_severity["критичный"]:
        verdict = "нет"
        reason = (f"Найдено критичных дефектов: {by_severity['критичный']}. С ними разработка и тестирование "
                  "будут опираться на догадки или приведут к неверной реализации.")
    elif by_severity["существенный"]:
        verdict = "да, с оговорками"
        reason = (f"Критичных дефектов нет, но существенных — {by_severity['существенный']}; "
                  "их нужно уточнить до начала работ по затронутым требованиям.")
    else:
        verdict, reason = "да", "Критичных и существенных дефектов не найдено."

    ranked = build_priorities(findings)
    return Summary(
        total_requirements=total_requirements, assigned_ids=assigned_ids,
        item_violations=sum(by_criterion.values()), by_criterion=by_criterion,
        not_assessable=not_assessable,
        set_findings=sum(1 for f in findings if f.scope == "набор"),
        by_severity=by_severity, critical=critical, verdict=verdict, verdict_reason=reason,
        priorities=ranked[:max_priorities], priorities_total=len(ranked),
    )
