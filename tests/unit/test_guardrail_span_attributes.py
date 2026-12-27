"""A guardrail span's attributes must be the names telemetry v2 reads."""

from neatlogs.instrumentation.manager import guardrail_span_attributes


def test_guardrail_attributes_are_prefixed_like_the_rest_of_the_sdk():
    attrs = guardrail_span_attributes("jailbreak-check", True)
    assert attrs == {
        "neatlogs.guardrail.name": "jailbreak-check",
        "neatlogs.guardrail.triggered": True,
    }


def test_the_name_reaches_the_telemetry_v2_payload():
    # telemetry v2 reads neatlogs.guardrail.name and falls back to the span's own name,
    # so an unprefixed key would silently label the guardrail with the span name.
    attrs = guardrail_span_attributes("jailbreak-check", False)
    assert attrs["neatlogs.guardrail.name"] == "jailbreak-check"
    assert attrs["neatlogs.guardrail.triggered"] is False
