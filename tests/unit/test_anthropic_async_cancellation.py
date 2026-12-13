"""Regression: cancelling an awaited anthropic call must end its span.

``asyncio.CancelledError`` inherits from ``BaseException``, not ``Exception``,
so the ``except Exception`` guards in the async anthropic wrappers let the
span stay open until SDK shutdown: the cancelled call produces no span at all
and the span stays registered as active.

Scope is the secondary async surfaces (``messages.parse``,
``messages.count_tokens``, legacy ``completions.create``).
"""

import asyncio
import types as _t

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

import neatlogs
from neatlogs._wrap_utils import set_neatlogs_provider


def _init():
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    set_neatlogs_provider(provider)
    neatlogs.init(
        api_key="test-key",
        disable_export=True,
        instrumentations=[],
        tracer_provider=provider,
        register_shutdown_handlers=False,
    )
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return exporter


async def _cancel_and_get_span(exporter, call, span_name):
    task = asyncio.create_task(call())
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.02)
    spans = [s for s in exporter.get_finished_spans() if s.name == span_name]
    assert spans, f"{span_name} span leaked open on cancellation"
    return spans[0]


async def _slow(*args, **kwargs):
    await asyncio.sleep(10)


def _assert_cancelled_span(span):
    assert span.status.status_code == StatusCode.UNSET
    assert span.attributes.get("neatlogs.stream.cancelled") is True


def test_anthropic_async_parse_cancel_ends_span():
    from neatlogs.anthropic import _extra_message_methods

    exporter = _init()
    messages = _t.SimpleNamespace()
    messages.parse = _slow
    _extra_message_methods(messages, is_async=True)

    span = asyncio.run(
        _cancel_and_get_span(
            exporter,
            lambda: messages.parse(
                model="claude-3-5-sonnet", messages=[{"role": "user", "content": "hi"}]
            ),
            "anthropic.messages.parse",
        )
    )
    _assert_cancelled_span(span)


def test_anthropic_async_count_tokens_cancel_ends_span():
    from neatlogs.anthropic import _extra_message_methods

    exporter = _init()
    messages = _t.SimpleNamespace()
    messages.count_tokens = _slow
    _extra_message_methods(messages, is_async=True)

    span = asyncio.run(
        _cancel_and_get_span(
            exporter,
            lambda: messages.count_tokens(
                model="claude-3-5-sonnet", messages=[{"role": "user", "content": "hi"}]
            ),
            "anthropic.messages.count_tokens",
        )
    )
    _assert_cancelled_span(span)


def test_anthropic_async_legacy_completions_cancel_ends_span():
    from neatlogs.anthropic import _patch_legacy_completions

    exporter = _init()
    completions = _t.SimpleNamespace()
    completions.create = _slow
    _patch_legacy_completions(completions, is_async=True)

    span = asyncio.run(
        _cancel_and_get_span(
            exporter,
            lambda: completions.create(model="claude-2.1", prompt="\n\nHuman: hi\n\nAssistant:"),
            "anthropic.completions.create",
        )
    )
    _assert_cancelled_span(span)
