"""A cancelled await must still end its span.

``asyncio.CancelledError`` derives from ``BaseException``, so the
``except Exception`` guards in the async Anthropic wrappers never see it and
the span stays open: it is never exported and stays registered as active until
SDK shutdown force-ends it. This covers the three async surfaces that shared
the shape: ``messages.parse``, ``messages.count_tokens`` and the legacy
``completions.create``.
"""

import asyncio

import pytest

import neatlogs.anthropic as nl_anthropic


class _Span:
    def __init__(self, name):
        self.name = name
        self.attrs = {}
        self.ended = False
        self.status = None
        self.recorded = None

    def set_attribute(self, key, value):
        self.attrs[key] = value

    def set_status(self, *args, **kwargs):
        self.status = (args, kwargs)

    def record_exception(self, error):
        self.recorded = error

    def end(self):
        self.ended = True


class _Tracer:
    def __init__(self):
        self.spans = []

    def start_span(self, name, attributes=None, **kwargs):
        span = _Span(name)
        self.spans.append(span)
        return span


class _Messages:
    def __init__(self):
        self.cleaned = False

    async def parse(self, **kwargs):
        await asyncio.sleep(30)

    async def count_tokens(self, **kwargs):
        await asyncio.sleep(30)


class _Completions:
    async def create(self, **kwargs):
        await asyncio.sleep(30)


async def _cancel(task):
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_cancelled_parse_ends_its_span(monkeypatch):
    tracer = _Tracer()
    monkeypatch.setattr(nl_anthropic, "get_provider_tracer", lambda: tracer)
    messages = _Messages()
    nl_anthropic._extra_message_methods(messages, is_async=True)

    await _cancel(asyncio.create_task(messages.parse(model="claude-3-5-sonnet")))

    assert len(tracer.spans) == 1
    span = tracer.spans[0]
    assert span.name == "anthropic.messages.parse"
    assert span.ended is True
    assert span.attrs.get("neatlogs.stream.cancelled") is True


@pytest.mark.asyncio
async def test_cancelled_count_tokens_ends_its_span(monkeypatch):
    tracer = _Tracer()
    monkeypatch.setattr(nl_anthropic, "get_provider_tracer", lambda: tracer)
    messages = _Messages()
    nl_anthropic._extra_message_methods(messages, is_async=True)

    await _cancel(asyncio.create_task(messages.count_tokens(model="claude-3-5-sonnet")))

    assert len(tracer.spans) == 1
    span = tracer.spans[0]
    assert span.name == "anthropic.messages.count_tokens"
    assert span.ended is True
    assert span.attrs.get("neatlogs.stream.cancelled") is True


@pytest.mark.asyncio
async def test_cancelled_legacy_completion_ends_its_span(monkeypatch):
    tracer = _Tracer()
    monkeypatch.setattr(nl_anthropic, "get_provider_tracer", lambda: tracer)
    completions = _Completions()
    nl_anthropic._patch_legacy_completions(completions, is_async=True)

    await _cancel(asyncio.create_task(completions.create(model="claude-2")))

    assert len(tracer.spans) == 1
    span = tracer.spans[0]
    assert span.name == "anthropic.completions.create"
    assert span.ended is True
    assert span.attrs.get("neatlogs.stream.cancelled") is True
