"""Regression tests: google-adk token counts follow the shared Gemini convention.

Gemini reports thinking (``thoughts_token_count``) outside ``candidates_token_count``, and every
other Google path (``google_genai``, ``vertex_ai``) folds it into completion and records it as
reasoning. The ADK runner collected only prompt and candidates, and it tested each count for
truthiness, so a provider that reports an explicit 0 read back as "not reported".
"""

from types import SimpleNamespace

from neatlogs.core.google_usage import COMPLETION_INCLUDES_REASONING
from neatlogs.google_adk import _collect_events

PROMPT = "neatlogs.llm.token_count.prompt"
COMPLETION = "neatlogs.llm.token_count.completion"
TOTAL = "neatlogs.llm.token_count.total"
REASONING = "neatlogs.llm.token_count.reasoning"


def _event(usage):
    return SimpleNamespace(
        content=SimpleNamespace(parts=[SimpleNamespace(text="hi")]),
        actions=SimpleNamespace(usage_metadata=usage),
        author="model",
    )


def _usage(**counts):
    fields = {
        "prompt_token_count": None,
        "candidates_token_count": None,
        "thoughts_token_count": None,
        "total_token_count": None,
    }
    fields.update(counts)
    return SimpleNamespace(**fields)


def _attributes(*usages):
    _, attributes = _collect_events([_event(usage) for usage in usages])
    return attributes


def test_an_explicit_zero_is_reported_as_zero():
    attributes = _attributes(
        _usage(prompt_token_count=0, candidates_token_count=0, total_token_count=0)
    )

    assert attributes[PROMPT] == 0
    assert attributes[COMPLETION] == 0
    assert attributes[TOTAL] == 0


def test_a_count_the_provider_never_reported_stays_absent():
    attributes = _attributes(_usage())

    assert PROMPT not in attributes
    assert COMPLETION not in attributes
    assert TOTAL not in attributes


def test_thinking_is_folded_into_completion_like_every_other_google_path():
    attributes = _attributes(
        _usage(
            prompt_token_count=3134,
            candidates_token_count=645,
            thoughts_token_count=3981,
            total_token_count=7760,
        )
    )

    assert attributes[PROMPT] == 3134
    assert attributes[COMPLETION] == 4626
    assert attributes[REASONING] == 3981
    assert attributes[TOTAL] == 7760
    assert attributes[COMPLETION_INCLUDES_REASONING] is True


def test_a_plain_model_is_not_flagged_as_including_reasoning():
    attributes = _attributes(
        _usage(prompt_token_count=8, candidates_token_count=5, total_token_count=13)
    )

    assert attributes[COMPLETION] == 5
    assert COMPLETION_INCLUDES_REASONING not in attributes
    assert REASONING not in attributes


def test_counts_accumulate_across_the_events_of_one_run():
    attributes = _attributes(
        _usage(prompt_token_count=4, candidates_token_count=6),
        _usage(prompt_token_count=1, candidates_token_count=2, thoughts_token_count=3),
    )

    assert attributes[PROMPT] == 5
    assert attributes[COMPLETION] == 11
    assert attributes[REASONING] == 3
    assert attributes[TOTAL] == 16


def test_a_reported_total_is_preferred_over_the_sum():
    # Gemini's total also counts tool-use prompt tokens, so it can exceed prompt + completion.
    attributes = _attributes(
        _usage(
            prompt_token_count=100,
            candidates_token_count=5,
            thoughts_token_count=20,
            total_token_count=140,
        )
    )

    assert attributes[COMPLETION] == 25
    assert attributes[TOTAL] == 140
