"""A guardrail span's attributes must be the names telemetry v2 reads."""

from types import SimpleNamespace

from neatlogs.core.telemetry_v2 import _semantic
from neatlogs.instrumentation.manager import guardrail_span_attributes


def _semantic_guardrail(attrs):
    # _semantic only reads .name off the span, so a namespace is enough here.
    return _semantic(SimpleNamespace(name="guardrail"), attrs, "GUARDRAIL")


def test_guardrail_attributes_are_prefixed_like_the_rest_of_the_sdk():
    attrs = guardrail_span_attributes("jailbreak-check", True)
    assert attrs == {
        "neatlogs.guardrail.name": "jailbreak-check",
        "neatlogs.guardrail.triggered": True,
    }


def test_the_guardrail_name_reaches_the_telemetry_v2_payload():
    # telemetry v2 reads neatlogs.guardrail.name and falls back to the span's own name,
    # so an unprefixed key silently labels the guardrail with the span name instead.
    semantic = _semantic_guardrail(guardrail_span_attributes("jailbreak-check", False))
    assert semantic["name"] == "jailbreak-check"
    assert semantic["triggered"] is False


def test_an_unprefixed_name_falls_back_to_the_span_name():
    # what the patch used to write: the name is lost and the span name is reported.
    semantic = _semantic_guardrail({"guardrail.name": "jailbreak-check"})
    assert semantic["name"] == "guardrail"
