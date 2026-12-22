import json

import pytest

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
        assert json.loads(spans["turn"].attributes["neatlogs.input.value"]) == {
            "message": "how long is delivery?"
        }
        assert "Three to five business days." in spans["turn"].attributes["neatlogs.trace.output"]
        assert "neatlogs.input.value" not in spans["step"].attributes
        assert live_trace_root(trace_id) is None
    finally:
        set_neatlogs_provider(None)


def test_trace_io_helpers_do_nothing_outside_a_trace():
    neatlogs.set_trace_input("nothing to attach to")
    neatlogs.set_trace_output("nothing to attach to")


def test_plain_text_is_stored_without_extra_quotes():
    exporter = _provider()
    try:
        with neatlogs.trace("turn", kind="WORKFLOW"):
            neatlogs.set_trace_input("where is my order?")
        (root,) = exporter.get_finished_spans()
        assert root.attributes["neatlogs.input.value"] == "where is my order?"
    finally:
        set_neatlogs_provider(None)


def test_a_request_from_another_service_uses_this_services_own_first_span():
    exporter = _provider()
    trace_id = "0af7651916cd43dd8448eb211c80319c"
    try:
        with neatlogs.extract_trace_context({"traceparent": f"00-{trace_id}-b7ad6b7169203331-01"}):
            with neatlogs.trace("handle request", kind="WORKFLOW"):
                with neatlogs.trace("step", kind="CHAIN"):
                    neatlogs.set_trace_input("hello")
        spans = {span.name: span for span in exporter.get_finished_spans()}
        assert spans["handle request"].attributes["neatlogs.input.value"] == "hello"
        assert "neatlogs.input.value" not in spans["step"].attributes
        assert live_trace_root(int(trace_id, 16)) is None
    finally:
        set_neatlogs_provider(None)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_a_langgraph_node_reaches_the_graph_root(is_async):
    graph = pytest.importorskip("langgraph.graph")
    from neatlogs.langchain import NeatlogsCallbackHandler

    def answer(state):
        neatlogs.set_trace_input("where is my order?")
        return state

    async def answer_async(state):
        return answer(state)

    exporter = _provider()
    try:
        builder = graph.StateGraph(dict)
        builder.add_node("answer", answer_async if is_async else answer)
        builder.add_edge(graph.START, "answer")
        builder.add_edge("answer", graph.END)
        await builder.compile().ainvoke(
            {"text": "hi"}, config={"callbacks": [NeatlogsCallbackHandler()]}
        )
        neatlogs.set_trace_input("after the graph")
        spans = exporter.get_finished_spans()
        carrying = {
            s.name: s.attributes["neatlogs.input.value"]
            for s in spans
            if "neatlogs.input.value" in s.attributes
        }
        root = next(span for span in spans if span.parent is None)
        assert carrying == {root.name: "where is my order?"}
    finally:
        set_neatlogs_provider(None)
