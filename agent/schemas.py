"""Схемы данных.

* Схемы ответов модели (pydantic) — по ним проверяется каждый JSON от LLM.
* Внутренние структуры агента: требование, результаты проверок.

Поля в ответах модели сделаны обязательными (без значений по умолчанию),
чтобы модель всегда их заполняла; «нет значения» — пустая строка или [].
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Status = Literal["выполнен", "нарушен", "нельзя оценить"]
Severity = Literal["критичный", "существенный", "незначительный"]
SeverityOrEmpty = Literal["критичный", "существенный", "незначительный", ""]
ItemCriterion = Literal[
    "necessary", "appropriate", "unambiguous", "complete", "singular",
    "feasible", "verifiable", "correct", "conforming",
]
SetCriterion = Literal[
    "complete", "consistent", "feasible", "comprehensible",
    "validatable", "ranked", "modifiable", "traceable",
]
GapArea = Literal[
    "ошибочные сценарии", "нефункциональные требования", "безопасность",
    "роли", "границы значений", "другое",
]


# ---------- Этап 2: нарезка ----------

class SegmentItem(BaseModel):
    block_id: int = Field(description="Номер блока [B…], из которого взято требование")
    doc_id: str = Field(description="Идентификатор требования в документе (например «Ф-1», «п. 3»); пустая строка, если номера нет")
    quote: str = Field(description="Дословная цитата требования из текста блока")
    summary: str = Field(description="Краткая формулировка требования, до 15 слов")
    kind: str = Field(description="Тип: функциональное, нефункциональное, данные, интеграция, API, интерфейс, критерий приёмки, ограничение")


class SegmentResponse(BaseModel):
    requirements: list[SegmentItem]


# ---------- Этап 3: проверка каждого требования ----------

class CriterionResult(BaseModel):
    criterion: ItemCriterion
    status: Status
    rationale: str = Field(description="Обоснование оценки, со ссылкой на текст")
    problem_quote: str = Field(description="Дословный проблемный фрагмент из документа; пустая строка, если критерий не нарушен")
    severity: SeverityOrEmpty = Field(description="Серьёзность нарушения; пустая строка, если не нарушен")
    fix: str = Field(description="Как переформулировать; пустая строка, если не нарушен")


class ItemCheck(BaseModel):
    req_id: str
    criteria: list[CriterionResult]


class ItemCheckResponse(BaseModel):
    results: list[ItemCheck]


# ---------- Этап 4: проверка набора ----------

class SetPropertyResult(BaseModel):
    property: SetCriterion
    status: Status
    rationale: str
    req_ids: list[str] = Field(description="REQ-идентификаторы, к которым относится вывод")
    quote: str = Field(description="Дословный фрагмент документа, подтверждающий вывод; пустая строка, если выполнен")
    severity: SeverityOrEmpty
    fix: str


class Conflict(BaseModel):
    req_ids: list[str] = Field(description="Ровно два противоречащих требования")
    quote_a: str
    quote_b: str
    explanation: str
    severity: Severity
    fix: str


class ConflictsResponse(BaseModel):
    """Ответ отдельного прохода поиска противоречий."""
    conflicts: list[Conflict]


class Duplicate(BaseModel):
    req_ids: list[str] = Field(description="Два или более дублирующих требования")
    explanation: str
    fix: str


class Gap(BaseModel):
    area: GapArea
    description: str = Field(description="Что именно пропущено")
    related_req_ids: list[str] = Field(description="Требования, рядом с которыми не хватает описания")
    severity: Severity
    fix: str = Field(description="Какое требование добавить")


class TermIssue(BaseModel):
    term: str = Field(description="Термин дословно, как в тексте")
    req_ids: list[str]
    explanation: str
    fix: str


class TerminologyIssue(BaseModel):
    variants: list[str] = Field(description="Разные слова для одного понятия, дословно как в тексте")
    req_ids: list[str]
    explanation: str
    fix: str


class SetCheckResponse(BaseModel):
    properties: list[SetPropertyResult]
    conflicts: list[Conflict]
    duplicates: list[Duplicate]
    gaps: list[Gap]
    undefined_terms: list[TermIssue]
    terminology: list[TerminologyIssue]


# ---------- Внутренние структуры ----------

class Requirement(BaseModel):
    req_id: str  # REQ-001
    doc_id: str  # как в документе или присвоенный агентом
    doc_id_assigned: bool  # True — номера в документе не было, присвоил агент
    quote: str
    summary: str
    kind: str
    location: str
    block_id: int


class DroppedFinding(BaseModel):
    """Вывод модели, отброшенный из-за неподтверждённой цитаты."""
    stage: str
    where: str
    quote: str


class ItemReport(BaseModel):
    requirement: Requirement
    criteria: list[CriterionResult]
