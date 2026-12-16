import json

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import neatlogs
from neatlogs._wrap_utils import set_neatlogs_provider
from neatlogs.core.span_processor import NeatlogsSpanProcessor, live_trace_root


def _provider():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(NeatlogsSpanProcessor(emit_completion_markers=False))
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    set_neatlogs_provider(provider)
    return exporter


def test_trace_input_and_output_land_on_the_root_from_a_nested_span():
    exporter = _provider()
    try:
        with neatlogs.trace("turn", kind="WORKFLOW") as root:
            trace_id = root.get_span_context().trace_id
            with neatlogs.trace("step", kind="CHAIN"):
                neatlogs.set_trace_input({"message": "how long is delivery?"})
                neatlogs.set_trace_output("Three to five business days.")
        spans = {span.name: span for span in exporter.get_finished_spans()}
        assert json.loads(spans["turn"].attributes["neatlogs.input.value"]) == {"message": "how long is delivery?"}
        assert "Three to five business days." in spans["turn"].attributes["neatlogs.trace.output"]
        assert "neatlogs.input.value" not in spans["step"].attributes
        assert live_trace_root(trace_id) is None
    finally:
        set_neatlogs_provider(None)


def test_trace_io_helpers_do_nothing_outside_a_trace():
    neatlogs.set_trace_input("nothing to attach to")
    neatlogs.set_trace_output("nothing to attach to")
