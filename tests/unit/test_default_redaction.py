"""Credentials are redacted before export, by default.

A decorated function that takes or returns a dict with an API key exported the
key in plain text. Redaction now runs on the span snapshot before the exporter
hands it on, and can be turned off with init(redact_secrets=False) or
NEATLOGS_REDACT_SECRETS=0.
"""

import json

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from neatlogs.core import redaction
from neatlogs.core.masking_exporter import MaskingSpanExporter

ANTHROPIC = "sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789"
OPENAI = "sk-proj-abcdefghijklmnopqrstuvwxyz0123456789"
GITHUB = "ghp_abcdefghijklmnopqrstuvwxyz0123456789"
AWS_SECRET = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"


def _export(attributes, *, redact_secrets=True, mask=None):
    provider = TracerProvider()
    span = provider.get_tracer("test").start_span("tool.setup", attributes=attributes)
    span.end()

    inner = InMemorySpanExporter()
    MaskingSpanExporter(inner, mask, redact_secrets=redact_secrets).export([span])
    exported = inner.get_finished_spans()
    assert len(exported) == 1
    return exported[0]


def test_keys_in_io_are_redacted_by_default():
    payload = {
        "anthropic": ANTHROPIC,
        "openai": OPENAI,
        "github": GITHUB,
        "aws_secret_access_key": AWS_SECRET,
    }
    span = _export(
        {
            "input.value": json.dumps(payload),
            "output.value": json.dumps({"token": ANTHROPIC}),
            "neatlogs.llm.token_count.prompt": 42,
        }
    )

    exported = dict(span.attributes)
    for secret in (ANTHROPIC, OPENAI, GITHUB, AWS_SECRET):
        assert secret not in exported["input.value"]
    assert ANTHROPIC not in exported["output.value"]
    assert exported["neatlogs.llm.token_count.prompt"] == 42


def test_secret_named_attributes_are_replaced():
    span = _export(
        {
            "openai_api_key": OPENAI,
            "http.request.header.authorization": f"Bearer {OPENAI}",
            "db.password": "hunter2",
            "user.email": "someone@example.com",
        }
    )

    exported = dict(span.attributes)
    assert exported["openai_api_key"] == "[REDACTED:credential]"
    assert exported["http.request.header.authorization"] == "[REDACTED:credential]"
    assert exported["db.password"] == "[REDACTED:credential]"
    assert exported["user.email"] == "someone@example.com"


def test_opt_out_keeps_the_raw_values():
    span = _export({"input.value": json.dumps({"openai": OPENAI})}, redact_secrets=False)

    assert OPENAI in dict(span.attributes)["input.value"]


def test_user_mask_still_runs_after_redaction():
    seen = {}

    def mask(snapshot):
        seen["input"] = snapshot["attributes"]["input.value"]
        snapshot["attributes"]["masked"] = "yes"
        return snapshot

    span = _export({"input.value": json.dumps({"openai": OPENAI})}, mask=mask)

    assert OPENAI not in seen["input"]
    assert dict(span.attributes)["masked"] == "yes"


def test_env_switch_disables_redaction(monkeypatch):
    monkeypatch.setenv(redaction.DISABLE_ENV, "0")
    assert redaction.redaction_enabled() is False

    monkeypatch.setenv(redaction.DISABLE_ENV, "1")
    assert redaction.redaction_enabled() is True

    monkeypatch.delenv(redaction.DISABLE_ENV)
    assert redaction.redaction_enabled() is True
