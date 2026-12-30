"""A Ctrl-C inside an Azure OpenAI call must still end the span."""

import asyncio
import types

import pytest
from opentelemetry.trace import StatusCode

import neatlogs.azure_openai as azure


class FakeSpan:
    def __init__(self):
        self.attrs = {}
        self.status = None
        self.exceptions = []
        self.ended = False

    def set_attribute(self, key, value):
        self.attrs[key] = value

    def set_status(self, status, description=None):
        self.status = status

    def record_exception(self, exc):
        self.exceptions.append(exc)

    def end(self):
        self.ended = True


class FakeTracer:
    def __init__(self, span):
        self._span = span

    def start_span(self, name=None, attributes=None):
        return self._span


@pytest.fixture
def span(monkeypatch):
    fake = FakeSpan()
    monkeypatch.setattr(azure, "get_provider_tracer", lambda: FakeTracer(fake))
    monkeypatch.setattr(azure, "is_suppressed", lambda: False)
    return fake


def _resource(create):
    return types.SimpleNamespace(create=create)


def test_chat_interrupt_ends_span(span):
    def create(**kwargs):
        raise KeyboardInterrupt

    completions = _resource(create)
    azure._patch_completions(completions)
    with pytest.raises(KeyboardInterrupt):
        completions.create(model="m", messages=[])
    assert span.ended
    assert span.status == StatusCode.ERROR
    assert isinstance(span.exceptions[0], KeyboardInterrupt)


def test_embeddings_interrupt_ends_span(span):
    def create(**kwargs):
        raise KeyboardInterrupt

    embeddings = _resource(create)
    azure._patch_embeddings(embeddings, sync=True)
    with pytest.raises(KeyboardInterrupt):
        embeddings.create(model="m", input="hi")
    assert span.ended
    assert span.status == StatusCode.ERROR


def test_async_chat_interrupt_ends_span(span):
    async def create(**kwargs):
        raise KeyboardInterrupt

    completions = _resource(create)
    azure._patch_async_completions(completions)
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(completions.create(model="m", messages=[]))
    assert span.ended
    assert span.status == StatusCode.ERROR


def test_generic_method_interrupt_ends_span(span):
    def create(**kwargs):
        raise KeyboardInterrupt

    resource = _resource(create)

    def start_attrs(kwargs):
        return {}

    start_attrs.__name__ = "azure_openai.test.create"
    azure._patch_method(
        resource, "create", "_patched", start_attrs, lambda *a: None, is_async=False
    )
    with pytest.raises(KeyboardInterrupt):
        resource.create()
    assert span.ended
    assert span.status == StatusCode.ERROR
