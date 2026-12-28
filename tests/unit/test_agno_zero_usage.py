from types import SimpleNamespace

from neatlogs.agno import _extract_usage


def test_zero_token_counts_are_preserved():
    response = SimpleNamespace(
        metrics=SimpleNamespace(
            input_tokens=0,
            prompt_tokens=5,
            output_tokens=0,
            completion_tokens=7,
            total_tokens=0,
            cache_read_tokens=0,
            cache_write_tokens=0,
            reasoning_tokens=0,
        )
    )

    assert _extract_usage(response) == {
        "neatlogs.llm.token_count.prompt": 0,
        "neatlogs.llm.token_count.completion": 0,
        "neatlogs.llm.token_count.total": 0,
        "neatlogs.llm.token_count.cache_read": 0,
        "neatlogs.llm.token_count.cache_write": 0,
        "neatlogs.llm.token_count.reasoning": 0,
    }
