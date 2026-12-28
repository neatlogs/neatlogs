"""Explicit zero-valued DSPy LM parameters should reach the span."""

import sys
import types

import neatlogs.dspy as dspy_wrapper


def _patched_lm(monkeypatch, tracer_provider, defaults):
    class LM:
        model = "fake-model"
        history = []

        def __init__(self):
            self.kwargs = dict(defaults)

        def __call__(self, prompt=None, messages=None, **kwargs):
            return ["ok"]

    fake_dspy = types.SimpleNamespace(LM=LM)
    monkeypatch.setitem(sys.modules, "dspy", fake_dspy)
    monkeypatch.setattr(
        dspy_wrapper,
        "get_provider_tracer",
        lambda: tracer_provider.get_tracer("neatlogs.dspy"),
    )
    dspy_wrapper._patch_lm_class()
    return LM()


def test_dspy_explicit_zero_params_override_lm_defaults(
    monkeypatch, tracer_provider, in_memory_span_exporter
):
    lm = _patched_lm(
        monkeypatch,
        tracer_provider,
        {"temperature": 0.7, "top_p": 0.9, "max_tokens": 128},
    )

    lm(prompt="hi", temperature=0.0, top_p=0, max_tokens=0)

    attrs = in_memory_span_exporter.get_finished_spans()[0].attributes
    assert attrs["neatlogs.llm.temperature"] == 0.0
    assert attrs["neatlogs.llm.top_p"] == 0
    assert attrs["neatlogs.llm.max_tokens"] == 0


def test_dspy_zero_lm_defaults_are_preserved(monkeypatch, tracer_provider, in_memory_span_exporter):
    lm = _patched_lm(
        monkeypatch,
        tracer_provider,
        {"temperature": 0.0, "top_p": 0},
    )

    lm(prompt="hi")

    attrs = in_memory_span_exporter.get_finished_spans()[0].attributes
    assert attrs["neatlogs.llm.temperature"] == 0.0
    assert attrs["neatlogs.llm.top_p"] == 0
    assert "neatlogs.llm.max_tokens" not in attrs
