"""The retriever-dedup mark must not outlive the parent span it was set for."""

from opentelemetry.sdk.trace import TracerProvider

from neatlogs.core.span_processor import NeatlogsSpanProcessor


def _provider():
    processor = NeatlogsSpanProcessor(own_all_spans=True)
    provider = TracerProvider()
    provider.add_span_processor(processor)
    return processor, provider.get_tracer("neatlogs.test")


def _retriever(tracer):
    with tracer.start_as_current_span("fetch") as span:
        span.set_attribute("neatlogs.internal", True)
        span.set_attribute("openinference.span.kind", "RETRIEVER")
        span.set_attribute("neatlogs.span.kind", "retriever")
        span.set_attribute("input.value", "q")
        span.set_attribute("output.value", "docs")


def test_retriever_under_a_non_retriever_parent_leaves_nothing_behind():
    processor, tracer = _provider()
    for _ in range(50):
        with tracer.start_as_current_span("workflow") as parent:
            parent.set_attribute("neatlogs.span.kind", "chain")
            _retriever(tracer)
    assert processor._retrievers_to_suppress == set()


def test_retriever_under_a_retriever_parent_is_still_marked_internal():
    processor, tracer = _provider()
    seen = []
    original = processor.unified_processor.process

    def spy(span):
        attrs = original(span)
        seen.append((span.name, dict(attrs)))
        return attrs

    processor.unified_processor.process = spy
    with tracer.start_as_current_span("oi-retriever") as parent:
        parent.set_attribute("openinference.span.kind", "RETRIEVER")
        parent.set_attribute("neatlogs.span.kind", "retriever")
        _retriever(tracer)
    assert processor._retrievers_to_suppress == set()
    parent_attrs = dict(seen)["oi-retriever"]
    assert parent_attrs.get("neatlogs.span.kind") == "retriever"
