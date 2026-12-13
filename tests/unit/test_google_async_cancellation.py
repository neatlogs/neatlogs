import asyncio

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from neatlogs._wrap_utils import set_neatlogs_provider
from neatlogs.google_genai import wrap_google_genai_client
from neatlogs.vertex_ai import wrap_vertex_ai_client

CALLS = ["generate_content", "embed_content", "count_tokens"]


class _Never:
    def __init__(self):
        self.started = asyncio.Event()

    async def __call__(self, *args, **kwargs):
        self.started.set()
        await asyncio.Event().wait()


async def _ok(*args, **kwargs):
    return None


class _Namespace:
    pass


def _llm_spans(exporter):
    return [
        s
        for s in exporter.get_finished_spans()
        if s.attributes.get("neatlogs.span.kind") != "workflow"
    ]


def _client(hang):
    models = _Namespace()
    for name in CALLS:
        setattr(models, name, hang if name == hang.name else _ok)
    client = _Namespace()
    client.models = _Namespace()
    for name in CALLS:
        setattr(client.models, name, lambda *a, **k: None)
    client.aio = _Namespace()
    client.aio.models = models
    return client


@pytest.mark.parametrize("wrapper", [wrap_google_genai_client, wrap_vertex_ai_client])
@pytest.mark.parametrize("call", CALLS)
def test_cancelled_async_call_ends_span(wrapper, call):
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    set_neatlogs_provider(provider)
    hang = _Never()
    hang.name = call
    client = _client(hang)
    wrapper(client)

    async def run():
        task = asyncio.ensure_future(getattr(client.aio.models, call)(model="m", contents="hi"))
        await hang.started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert len(_llm_spans(exporter)) == 1


@pytest.mark.parametrize("wrapper", [wrap_google_genai_client, wrap_vertex_ai_client])
@pytest.mark.parametrize("call", CALLS)
def test_completed_async_call_exports_one_span(wrapper, call):
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    set_neatlogs_provider(provider)
    hang = _Never()
    hang.name = "none"
    client = _client(hang)
    wrapper(client)

    asyncio.run(getattr(client.aio.models, call)(model="m", contents="hi"))
    assert len(_llm_spans(exporter)) == 1
