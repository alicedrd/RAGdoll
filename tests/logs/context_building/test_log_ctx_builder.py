import pytest

from ragdologist.core.exceptions import ContextBuildError
from ragdologist.models.api.search import SearchResElement
from ragdologist.services.context_builder import ContextBuilder


class FakeGenerator:
    """Counts 1 token per chars for convenient testing."""

    def count_tokens(
        self, text: str, fallback_chars_per_token: float = 3.5
    ) -> int:
        return len(text)


def _make_result(
    record_id: str,
    extract: str,
    *,
    doc_id: str = "doc1",
    doc_name: str | None = "app.log",
    timestamp: float | None = None,
) -> SearchResElement:
    return SearchResElement(
        record_id=record_id,
        doc_id=doc_id,
        doc_name=doc_name,
        extract=extract,
        timestamp=timestamp,
    )


def test_build_raises_when_fixed_cost_exceeds_token_limit():
    builder = ContextBuilder(
        token_limit=50,
        generator=FakeGenerator(),  # type: ignore[arg-type]
        framing_buffer=32,
    )
    with pytest.raises(ContextBuildError):
        builder.build("my query", [_make_result("r1", "hello")])


def test_build_sorts_used_results_chronologically_with_none_last():
    builder = ContextBuilder(
        token_limit=5000,
        generator=FakeGenerator(),  # type: ignore[arg-type]
        framing_buffer=10,
    )
    results = [
        _make_result("r_none", "no timestamp", timestamp=None),
        _make_result("r_late", "later event", timestamp=2000.0),
        _make_result("r_early", "earlier event", timestamp=1000.0),
    ]

    ctx = builder.build("what happened?", results)

    assert [r.record_id for r in ctx.used_results] == ["r_early", "r_late", "r_none"]
    # [1], [2], [3] must follow chronological order in prompt
    pos_1 = ctx.user_prompt.index("[1 | source=app.log | timestamp=")
    pos_2 = ctx.user_prompt.index("[2 | source=app.log | timestamp=")
    pos_3 = ctx.user_prompt.index("[3 | source=app.log]")
    assert pos_1 < pos_2 < pos_3
    assert ctx.user_prompt.index("earlier event") < ctx.user_prompt.index("later event")
    assert ctx.user_prompt.index("later event") < ctx.user_prompt.index("no timestamp")


def test_build_respects_budget_and_skips_oversized_extract():
    gen = FakeGenerator()
    builder = ContextBuilder(
        token_limit=1000,
        generator=gen,  # type: ignore[arg-type]
        max_skips=2,
        framing_buffer=10,
    )
    # On calcule le coût fixe pour fixer une limite serrée qui accepte r1 et r3, mais pas r2
    empty_user = builder._build_user_prompt("q", [])
    fixed = gen.count_tokens(f"{builder._SYSTEM_PROMPT} {empty_user}") + 10
    small_1 = _make_result("r1", "short one")
    huge = _make_result("r2", "x" * 200)
    small_2 = _make_result("r3", "short two")

    cost_1 = gen.count_tokens(builder._format_search_result(0, small_1))
    cost_3 = gen.count_tokens(
        "\n\n---\n\n" + builder._format_search_result(1, small_2)
    )
    builder.token_limit = fixed + cost_1 + cost_3 + 5  # enough r1 + r3 but not for huge

    ctx = builder.build("q", [small_1, huge, small_2])

    assert [r.record_id for r in ctx.used_results] == ["r1", "r3"]
    assert ctx.token_count <= builder.token_limit
    assert "short one" in ctx.user_prompt
    assert "short two" in ctx.user_prompt
    assert "x" * 200 not in ctx.user_prompt


def test_build_stops_after_max_cumulated_skips():
    gen = FakeGenerator()
    builder = ContextBuilder(
        token_limit=1000,
        generator=gen,  # type: ignore[arg-type]
        max_skips=2,
        framing_buffer=10,
    )
    empty_user = builder._build_user_prompt("q", [])
    fixed = gen.count_tokens(f"{builder._SYSTEM_PROMPT} {empty_user}") + 10
    builder.token_limit = fixed + 80

    huge_1 = _make_result("h1", "a" * 200)
    small_between = _make_result("ok", "ok")
    huge_2 = _make_result("h2", "b" * 200) 
    small_after = _make_result("ok2", "tiny") 
    last_small = _make_result("late", "eventinier")

    ctx = builder.build("q", [huge_1, small_between, huge_2, small_after, last_small])

    assert [r.record_id for r in ctx.used_results] == ["ok", "ok2"]
    assert "eventinier" not in ctx.user_prompt


def test_build_uses_doc_id_when_doc_name_is_missing():
    builder = ContextBuilder(
        token_limit=5000,
        generator=FakeGenerator(),  # type: ignore[arg-type]
        framing_buffer=10,
    )
    res = _make_result("r1", "log line", doc_id="doc-42", doc_name=None)

    ctx = builder.build("q", [res])

    assert "[1 | source=doc-42]" in ctx.user_prompt


def test_build_with_empty_search_results():
    builder = ContextBuilder(
        token_limit=5000,
        generator=FakeGenerator(),  # type: ignore[arg-type]
        framing_buffer=10,
    )

    ctx = builder.build("q", [])

    assert ctx.used_results == []
    assert ctx.token_count <= builder.token_limit
    assert "Question:\nq" in ctx.user_prompt
