from types import SimpleNamespace

from neatlogs.crewai import _extract_token_usage


def test_zero_token_counts_preserved():
    result = SimpleNamespace(
        token_usage={
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cached_tokens": 0,
        }
    )
    assert _extract_token_usage(result) == {
        "neatlogs.llm.token_count.prompt": 0,
        "neatlogs.llm.token_count.completion": 0,
        "neatlogs.llm.token_count.total": 0,
        "neatlogs.llm.token_count.cache_read": 0,
    }


def test_missing_counts_omitted():
    result = SimpleNamespace(token_usage={"prompt_tokens": 5})
    assert _extract_token_usage(result) == {"neatlogs.llm.token_count.prompt": 5}
