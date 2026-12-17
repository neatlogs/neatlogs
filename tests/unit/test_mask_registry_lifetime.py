"""Per-span masks must not accumulate in the module registry.

``register_mask`` runs once per span, so a mask built per call (a closure over
request data, a ``functools.partial``) used to be retained for the lifetime of
the process: the registry kept a strong reference and nothing ever released it.
"""

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from neatlogs.core import mask as mask_module
from neatlogs.core.mask import register_mask
from neatlogs.core.masking_exporter import MaskingSpanExporter
from neatlogs.core.span_processor import NeatlogsSpanProcessor


def _pipeline(mask=None):
    provider = TracerProvider(resource=Resource.create({}))
    inner = InMemorySpanExporter()
    provider.add_span_processor(NeatlogsSpanProcessor(mask=mask, own_all_spans=True))
    provider.add_span_processor(SimpleSpanProcessor(MaskingSpanExporter(inner, mask)))
    return provider, inner


def _emit(provider, mask_id=None):
    span = provider.get_tracer("neatlogs.test").start_span("child")
    span.set_attribute("openinference.span.kind", "CHAIN")
    if mask_id is not None:
        span.set_attribute("neatlogs.mask_id", mask_id)
    span.set_attribute("input.value", "IN")
    span.end()


def test_per_span_masks_are_released_after_export():
    mask_module._MASK_REGISTRY.clear()
    provider, inner = _pipeline()
    try:
        for _ in range(50):
            # a payload this size makes a retained closure obvious in a heap dump
            captured = "x" * 1000
            _emit(provider, register_mask(lambda snapshot, c=captured: snapshot))
    finally:
        provider.shutdown()

    assert len(inner.get_finished_spans()) == 50
    assert mask_module._MASK_REGISTRY == {}


def test_shared_mask_still_applies_to_every_span():
    mask_module._MASK_REGISTRY.clear()
    calls = {"n": 0}

    def shared(snapshot):
        calls["n"] += 1
        attributes = snapshot.get("attributes", {})
        if "input.value" in attributes:
            attributes["input.value"] = "[S]" + str(attributes["input.value"])
        return snapshot

    provider, inner = _pipeline()
    try:
        for _ in range(3):
            _emit(provider, register_mask(shared))
    finally:
        provider.shutdown()

    exported = inner.get_finished_spans()
    assert calls["n"] == 3
    assert [s.attributes["input.value"] for s in exported] == ["[S]IN"] * 3
    assert mask_module._MASK_REGISTRY == {}
