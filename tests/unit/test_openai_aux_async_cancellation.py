"""Cancelling an async auxiliary call must end its span.

embeddings, images and audio all go through the same async wrapper, which only
caught Exception. asyncio.CancelledError is a BaseException, so a cancelled
call left its span open forever.
"""

import asyncio

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from neatlogs._wrap_utils import set_neatlogs_provider
from neatlogs.openai import _patch_method


@pytest.fixture
def span_exporter():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    set_neatlogs_provider(provider)
    yield exporter
    set_neatlogs_provider(None)
    provider.shutdown()


def _start_attrs(kwargs):
    return {}


_start_attrs.__name__ = "openai.embeddings.create"


def _finalize(span, response, duration_ms):
    span.set_status(StatusCode.OK)
    span.end()


from opentelemetry.trace import StatusCode  # noqa: E402


class _Resource:
    def __init__(self):
        self.release = asyncio.Event()

    async def create(self, *args, **kwargs):
        await self.release.wait()


@pytest.mark.asyncio
async def test_cancelled_aux_call_ends_the_span(span_exporter):
    resource = _Resource()
    _patch_method(resource, "create", "_neatlogs_create_patched", _start_attrs, _finalize, True)

    task = asyncio.create_task(resource.create(model="text-embedding-3-small"))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    spans = [
        s for s in span_exporter.get_finished_spans() if s.name == "openai.embeddings.create"
    ]
    assert len(spans) == 1
    assert spans[0].attributes["neatlogs.stream.cancelled"] is True
    assert not [event for event in spans[0].events if event.name == "exception"]


@pytest.mark.asyncio
async def test_a_real_error_is_still_an_error(span_exporter):
    class _Failing:
        async def create(self, *args, **kwargs):
            raise ValueError("bad input")

    resource = _Failing()
    _patch_method(resource, "create", "_neatlogs_create_patched", _start_attrs, _finalize, True)

    with pytest.raises(ValueError):
        await resource.create(model="text-embedding-3-small")

    spans = [
        s for s in span_exporter.get_finished_spans() if s.name == "openai.embeddings.create"
    ]
    assert len(spans) == 1
    assert spans[0].status.status_code.name == "ERROR"
