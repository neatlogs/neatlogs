import importlib
from typing import TypedDict
from uuid import uuid4

import pytest

pytest.importorskip("langchain_core")


class State(TypedDict):
    text: str


def _handler(monkeypatch, tracer_provider):
    integration = importlib.import_module("neatlogs.langchain")
    monkeypatch.setattr(
        integration, "get_tracer", lambda: tracer_provider.get_tracer("neatlogs.test")
    )
    monkeypatch.setattr(integration, "_auto_root_enabled", lambda: False)
    return integration.NeatlogsCallbackHandler()


def _graph(name=None):
    langgraph_graph = pytest.importorskip("langgraph.graph")
    builder = langgraph_graph.StateGraph(State)
    builder.add_node("classify", lambda state: {"text": state["text"].upper()})
    builder.add_edge(langgraph_graph.START, "classify")
    builder.add_edge("classify", langgraph_graph.END)
    return builder.compile(name=name) if name else builder.compile()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("graph_name", "config", "expected"),
    [
        (None, {}, "LangGraph"),
        ("dm_graph", {}, "dm_graph"),
        (None, {"run_name": "dm-processing graph"}, "dm-processing graph"),
    ],
)
async def test_graph_span_uses_the_graph_run_name(
    monkeypatch, tracer_provider, in_memory_span_exporter, graph_name, config, expected
):
    handler = _handler(monkeypatch, tracer_provider)
    await _graph(graph_name).ainvoke({"text": "hi"}, config={"callbacks": [handler], **config})

    spans = in_memory_span_exporter.get_finished_spans()
    roots = [span for span in spans if span.parent is None]
    assert [span.name for span in roots] == [expected]
    assert "classify" in [span.name for span in spans]
    assert not [span for span in spans if span.name.startswith("langchain.chain.")]


@pytest.mark.asyncio
async def test_older_langgraph_class_id_does_not_hide_the_graph_name(
    monkeypatch, tracer_provider, in_memory_span_exporter
):
    # LangGraph 0.1 passes the serialized graph (class CompiledStateGraph) and name="LangGraph".
    handler = _handler(monkeypatch, tracer_provider)
    graph_run, chain_run = uuid4(), uuid4()
    serialized = {"id": ["langgraph", "graph", "state", "CompiledStateGraph"]}
    await handler.on_chain_start(serialized, {}, run_id=graph_run, name="LangGraph")
    await handler.on_chain_start(
        {"id": ["langchain", "schema", "runnable", "RunnableSequence"]},
        {},
        run_id=chain_run,
        parent_run_id=graph_run,
        name="RunnableSequence",
    )
    await handler.on_chain_end({}, run_id=chain_run, parent_run_id=graph_run)
    await handler.on_chain_end({}, run_id=graph_run)

    names = [span.name for span in in_memory_span_exporter.get_finished_spans()]
    assert names == ["langchain.chain.RunnableSequence", "LangGraph"]
