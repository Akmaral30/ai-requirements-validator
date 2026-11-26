from __future__ import annotations

import json

import pytest

from agent.errors import LLMError, MissingApiKeyError
from agent.llm import GeminiClient, ask_json, inline_schema
from agent.prompts import render
from agent.quotes import QuoteIndex, normalize
from agent.schemas import ItemCheckResponse, SegmentResponse
from fakes import FakeLLM

SOURCE = "* **Ф-1.** Держатель активной карты KZT задаёт порог от 1 000 до 1 000 000 ₸ — включительно.\n| `amount` | integer | 32 bit |"


# ---------- цитаты ----------

@pytest.mark.parametrize("quote", [
    "Держатель активной карты KZT задаёт порог",
    "Ф-1. Держатель активной карты",           # без звёздочек Markdown
    "держатель   АКТИВНОЙ\nкарты",               # регистр и переносы
    "от 1 000 до 1 000 000 ₸ - включительно",    # другое тире
    "задает порог",                               # ё/е
    "amount integer 32 bit",                      # ячейки таблицы
    "Держатель … включительно",                   # многоточие внутри
])
def test_quote_found(quote):
    assert QuoteIndex(SOURCE).contains(quote)


@pytest.mark.parametrize("quote", [
    "Держатель карты задаёт порог",   # пропущено слово — не дословно
    "до 2 000 000 ₸",
    "включительно … Держатель",       # части не по порядку
    "", "  ", "ab",
])
def test_quote_not_found(quote):
    assert not QuoteIndex(SOURCE).contains(quote)


def test_normalize_quotes():
    assert normalize("«Порог, ₸»") == normalize('"Порог, ₸"')


# ---------- схема и ask_json ----------

def test_inline_schema_has_no_refs():
    s = json.dumps(inline_schema(ItemCheckResponse), ensure_ascii=False)
    assert "$ref" not in s and "$defs" not in s
    assert '"enum"' in s and "нарушен" in s


def test_ask_json_retries_on_invalid_json():
    answers = iter(["это не json", {"requirements": "не список"},
                    {"requirements": [{"block_id": 1, "doc_id": "", "quote": "q", "summary": "s", "kind": "k"}]}])
    llm = FakeLLM(lambda p, s: next(answers))
    res = ask_json(llm, "запрос", SegmentResponse, system="sys", max_attempts=3)
    assert res.requirements[0].block_id == 1
    assert len(llm.prompts) == 3
    assert "предыдущий ответ отклонён" in llm.prompts[1]


def test_ask_json_extra_validation_and_give_up():
    llm = FakeLLM(lambda p, s: {"requirements": []})
    with pytest.raises(LLMError, match="не вернула корректный JSON"):
        ask_json(llm, "q", SegmentResponse, system="s", max_attempts=2,
                 validate=lambda r: ["пустой список"] if not r.requirements else [])
    assert "пустой список" in llm.prompts[1]


def test_ask_json_strips_code_fence():
    llm = FakeLLM(lambda p, s: '```json\n{"requirements": []}\n```')
    assert ask_json(llm, "q", SegmentResponse, system="s").requirements == []


# ---------- Gemini-клиент без сети ----------

class _Resp:
    def __init__(self, text):
        self.text = text


def _gemini_with(responses, fallback=None):
    sleeps: list[float] = []
    c = GeminiClient("fake-key", "gemini-test", request_interval_sec=0, max_retries=4,
                     sleep=sleeps.append, fallback_model=fallback)
    it = iter(responses)

    def gen(**kw):
        c.seen_models.append(kw["model"])
        r = next(it)
        if isinstance(r, Exception):
            raise r
        return _Resp(r)

    c.seen_models = []
    c._client.models.generate_content = gen  # type: ignore[method-assign]
    return c, sleeps


def test_gemini_retries_429_and_5xx_with_growing_pause():
    from google.genai import errors

    c, sleeps = _gemini_with([
        errors.APIError(429, {"error": {"message": "quota"}}),
        errors.APIError(503, {"error": {"message": "overloaded"}}),
        '{"ok": true}',
    ])
    assert c.generate("p", system="s", schema={}) == '{"ok": true}'
    assert sleeps == [2.0, 4.0]


def test_gemini_uses_server_retry_delay():
    from google.genai import errors

    err = errors.APIError(429, {"error": {"details": [{"retryDelay": "17s"}]}})
    c, sleeps = _gemini_with([err, "{}"])
    c.generate("p", system="s", schema={})
    assert sleeps == [18.0]


def test_gemini_bad_key_message():
    from google.genai import errors

    c, _ = _gemini_with([errors.APIError(403, {"error": {"message": "denied"}})])
    with pytest.raises(LLMError, match="Ключ Gemini API отклонён"):
        c.generate("p", system="s", schema={})


def test_missing_key_message():
    with pytest.raises(MissingApiKeyError, match="aistudio.google.com"):
        GeminiClient(None, "m")


def test_prompt_render_requires_all_values(tmp_path, monkeypatch):
    import agent.prompts as pr

    (tmp_path / "x.md").write_text("Привет, {{name}}! {{other}}", encoding="utf-8")
    monkeypatch.setattr(pr, "PROMPTS_DIR", tmp_path)
    assert render("x", name="мир", other="") == "Привет, мир! "
    with pytest.raises(KeyError):
        render("x", name="мир")


# ---------- регрессии по итогам ревью ----------

def test_quote_with_markup_before_punctuation():
    idx = QuoteIndex("Метод `POST /pay`, затем ответ **200**. Поле (`amount` ) обязательно.")
    assert idx.contains("Метод POST /pay, затем")
    assert idx.contains("ответ 200.")
    assert idx.contains("Поле (amount) обязательно")


def test_short_terms_are_word_bounded():
    idx = QuoteIndex("Вход в ЛК по паролю. Данные хранятся в БД.")
    assert idx.contains_term("ЛК") and idx.contains_term("БД")
    assert not idx.contains_term("Д")     # слишком коротко
    assert not idx.contains_term("ро")    # кусок слова «паролю», не термин
    assert not idx.contains("ЛК")         # обычные цитаты по-прежнему от 3 символов


def test_bad_number_in_env(monkeypatch):
    from agent.config import load_settings
    from agent.errors import AgentError

    monkeypatch.setenv("BATCH_SIZE", "5шт")
    with pytest.raises(AgentError, match="BATCH_SIZE"):
        load_settings()


def test_negative_context_is_clamped(monkeypatch):
    from agent.config import load_settings

    monkeypatch.setenv("DOC_CONTEXT_CHARS", "-1000")
    assert load_settings().doc_context_chars == 0


def test_gemini_switches_to_fallback_when_overloaded():
    from google.genai import errors

    busy = [errors.APIError(503, {"error": {"message": "high demand"}})] * 4
    c, _ = _gemini_with(busy + ['{"a": 1}', '{"b": 2}'], fallback="gemini-lite")
    assert c.generate("p", system="s", schema={}) == '{"a": 1}'
    assert c.seen_models == ["gemini-test"] * 4 + ["gemini-lite"]
    c.generate("p", system="s", schema={})  # дальше сразу запасная
    assert c.seen_models[-1] == "gemini-lite"
    assert c.describe().startswith("gemini-lite — запасная модель: основная gemini-test была недоступна")


def test_gemini_without_fallback_gives_up():
    from google.genai import errors

    c, _ = _gemini_with([errors.APIError(503, {"error": {}})] * 4)
    with pytest.raises(LLMError, match="не ответил после 4 попыток"):
        c.generate("p", system="s", schema={})


def test_describe_lists_both_models():
    from google.genai import errors

    c, _ = _gemini_with(['{}', errors.APIError(503, {})] + [errors.APIError(503, {})] * 3 + ['{}'],
                        fallback="gemini-lite")
    c.generate("p", system="s", schema={})
    c.generate("p", system="s", schema={})
    assert c.describe().startswith("gemini-test — 1 запрос(ов), gemini-lite — 1 запрос(ов) (запасная")


def test_quote_glued_with_slash():
    idx = QuoteIndex("**403.** Доступ запрещен.\nДля чужой карты возвращается 404. Ответ: Да / Нет")
    assert idx.contains("403. Доступ запрещен. / Для чужой карты возвращается 404.")
    assert idx.contains("Ответ: Да / Нет")                       # « / » внутри документа
    assert not idx.contains("Для чужой карты возвращается 404. / 403. Доступ запрещен.")  # не по порядку
    assert not idx.contains("403. Доступ запрещен. / выдумка")


def test_gemini_fallback_chain_goes_in_order():
    from google.genai import errors

    busy = [errors.APIError(503, {"error": {}})] * 4
    c, _ = _gemini_with(busy + busy + ['{"ok": 1}'], fallback=["gemini-mid", "gemini-lite"])
    assert c.generate("p", system="s", schema={}) == '{"ok": 1}'
    assert c.seen_models == ["gemini-test"] * 4 + ["gemini-mid"] * 4 + ["gemini-lite"]
    assert c.describe().startswith("gemini-lite — запасная модель")


def test_gemini_chain_exhausted_gives_up():
    from google.genai import errors

    c, _ = _gemini_with([errors.APIError(503, {"error": {}})] * 12, fallback=["gemini-mid", "gemini-lite"])
    with pytest.raises(LLMError, match="не ответил"):
        c.generate("p", system="s", schema={})
    assert c.seen_models.count("gemini-lite") == 4


def test_fallback_list_from_env(monkeypatch):
    from agent.config import load_settings

    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", " gemini-3.6-flash , gemini-3.5-flash-lite ,")
    assert load_settings().fallback_model == ["gemini-3.6-flash", "gemini-3.5-flash-lite"]


# ---------- кэш ответов ----------

def test_cache_resumes_without_new_calls(tmp_path):
    from agent.cache import CachedLLM

    calls = []
    inner = FakeLLM(lambda p, s: calls.append(p) or {"answer": p})
    llm = CachedLLM(inner, tmp_path / ".cache")
    assert llm.generate("q1", system="s", schema={}) == '{"answer": "q1"}'
    llm.generate("q2", system="s", schema={})

    again = CachedLLM(FakeLLM(lambda p, s: calls.append(p) or {"answer": "НОВЫЙ"}), tmp_path / ".cache")
    assert again.generate("q1", system="s", schema={}) == '{"answer": "q1"}'  # из кэша
    assert again.generate("q3", system="s", schema={}) == '{"answer": "НОВЫЙ"}'  # нового нет — к модели
    assert calls == ["q1", "q2", "q3"] and again.hits == 1


def test_cache_key_depends_on_system_and_schema(tmp_path):
    from agent.cache import CachedLLM

    n = {"c": 0}

    def handler(p, s):
        n["c"] += 1
        return {"n": n["c"]}

    llm = CachedLLM(FakeLLM(handler), tmp_path)
    a = llm.generate("q", system="s1", schema={})
    b = llm.generate("q", system="s2", schema={})
    c = llm.generate("q", system="s1", schema={"type": "object"})
    assert len({a, b, c}) == 3


def test_cache_ignores_broken_file(tmp_path):
    from agent.cache import CachedLLM

    llm = CachedLLM(FakeLLM(lambda p, s: {"ok": 1}), tmp_path)
    key = llm._key("q", "s", {})
    (tmp_path / f"{key}.json").write_text("{битый", encoding="utf-8")
    assert llm.generate("q", system="s", schema={}) == '{"ok": 1}'


def test_cache_describe_counts_cached_models(tmp_path):
    from google.genai import errors
    from agent.cache import CachedLLM

    c, _ = _gemini_with([errors.APIError(503, {})] * 4 + ['{"a": 1}'], fallback="gemini-lite")
    CachedLLM(c, tmp_path).generate("p", system="s", schema={})  # ответила запасная, легло в кэш
    c2, _ = _gemini_with([], fallback="gemini-lite")
    again = CachedLLM(c2, tmp_path)
    again.generate("p", system="s", schema={})  # из кэша, к модели не ходили
    assert again.hits == 1 and c2.seen_models == []
    assert again.describe().startswith("gemini-lite — запасная модель")
