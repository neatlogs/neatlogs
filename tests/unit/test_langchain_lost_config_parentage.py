import asyncio
import importlib
import sys
from uuid import uuid4

import pytest

FakeMessagesListChatModel = pytest.importorskip(
    "langchain_core.language_models.fake_chat_models"
).FakeMessagesListChatModel
AIMessage = pytest.importorskip("langchain_core.messages").AIMessage
RunnableLambda = pytest.importorskip("langchain_core.runnables").RunnableLambda
RunnableGenerator = pytest.importorskip("langchain_core.runnables").RunnableGenerator


@pytest.mark.asyncio
async def test_model_call_without_config_inside_async_node_nests_under_the_node(
    monkeypatch, tracer_provider, in_memory_span_exporter
):
    # On Python < 3.11 LangChain cannot hand an async child its config, so a
    # model call inside an async node that passes no config never received the
    # run's callbacks. The handler must still record it under that node.
    integration = importlib.import_module("neatlogs.langchain")
    monkeypatch.setattr(
        integration, "get_tracer", lambda: tracer_provider.get_tracer("neatlogs.test")
    )
    monkeypatch.setattr(integration, "_auto_root_enabled", lambda: False)
    handler = integration.NeatlogsCallbackHandler()
    model = FakeMessagesListChatModel(responses=[AIMessage(content="reply")])

    async def classify(_):
        return await model.ainvoke("classify this")

    node = RunnableLambda(classify).with_config(
        run_name="classify", metadata={"langgraph_node": "classify"}
    )
    await node.ainvoke({}, config={"callbacks": [handler]})

    spans = in_memory_span_exporter.get_finished_spans()
    by_id = {span.context.span_id: span for span in spans}
    models = [span for span in spans if span.attributes.get("neatlogs.span.kind") == "llm"]
    assert len(models) == 1
    assert models[0].parent is not None
    assert by_id[models[0].parent.span_id].name == "classify"


@pytest.mark.asyncio
async def test_handler_does_not_reach_model_calls_outside_its_runs(
    monkeypatch, tracer_provider, in_memory_span_exporter
):
    integration = importlib.import_module("neatlogs.langchain")
    monkeypatch.setattr(
        integration, "get_tracer", lambda: tracer_provider.get_tracer("neatlogs.test")
    )
    monkeypatch.setattr(integration, "_auto_root_enabled", lambda: False)
    handler = integration.NeatlogsCallbackHandler()
    await RunnableLambda(lambda _: "done").ainvoke({}, config={"callbacks": [handler]})

    model = FakeMessagesListChatModel(responses=[AIMessage(content="later")])
    await model.ainvoke("unrelated call after the run")

    spans = in_memory_span_exporter.get_finished_spans()
    assert not [span for span in spans if span.attributes.get("neatlogs.span.kind") == "llm"]


def _integration(monkeypatch, tracer_provider):
    integration = importlib.import_module("neatlogs.langchain")
    monkeypatch.setattr(
        integration, "get_tracer", lambda: tracer_provider.get_tracer("neatlogs.test")
    )
    monkeypatch.setattr(integration, "_auto_root_enabled", lambda: False)
    return integration


def _model():
    return FakeMessagesListChatModel(responses=[AIMessage(content="reply")])


@pytest.mark.asyncio
async def test_calls_beside_or_after_an_interrupted_stream_are_not_recorded(
    monkeypatch, tracer_provider, in_memory_span_exporter
):
    handler = _integration(monkeypatch, tracer_provider).NeatlogsCallbackHandler()

    async def chunks(_):
        for index in range(3):
            yield index

    stream = RunnableGenerator(chunks).astream({}, config={"callbacks": [handler]})
    await stream.__anext__()
    await _model().ainvoke("unrelated, while streaming")
    await stream.aclose()
    await _model().ainvoke("unrelated, after the stream")

    kinds = [
        s.attributes.get("neatlogs.span.kind") for s in in_memory_span_exporter.get_finished_spans()
    ]
    assert "llm" not in kinds


@pytest.mark.asyncio
async def test_an_inner_handler_hands_recording_back_to_the_outer_one(
    monkeypatch, tracer_provider, in_memory_span_exporter
):
    integration = _integration(monkeypatch, tracer_provider)
    outer, inner = integration.NeatlogsCallbackHandler(), integration.NeatlogsCallbackHandler()
    outer_run, inner_run = uuid4(), uuid4()
    await outer.on_chain_start({}, {}, run_id=outer_run, metadata={"langgraph_node": "outer"})
    await inner.on_chain_start({}, {}, run_id=inner_run, metadata={"langgraph_node": "inner"})
    await inner.on_chain_end({}, run_id=inner_run)
    await _model().ainvoke("still inside the outer node")
    await outer.on_chain_end({}, run_id=outer_run)
    await _model().ainvoke("outside")

    spans = in_memory_span_exporter.get_finished_spans()
    by_id = {span.context.span_id: span for span in spans}
    models = [span for span in spans if span.attributes.get("neatlogs.span.kind") == "llm"]
    assert [by_id[span.parent.span_id].name for span in models] == ["outer"]


@pytest.mark.asyncio
@pytest.mark.parametrize("claimed_first", [False, True])
async def test_a_task_that_outlives_its_node_is_recorded_only_when_langchain_reports_it(
    monkeypatch, tracer_provider, in_memory_span_exporter, claimed_first
):
    graph = pytest.importorskip("langgraph.graph")
    handler = _integration(monkeypatch, tracer_provider).NeatlogsCallbackHandler()
    node_ended, detached_done = asyncio.Event(), asyncio.Event()
    tasks = []

    class SlowModel(FakeMessagesListChatModel):
        async def _agenerate(self, *args, **kwargs):
            await node_ended.wait()
            return await super()._agenerate(*args, **kwargs)

    async def detached():
        # A call that began inside the node may settle after it; a new one is not the graph's.
        if claimed_first:
            await SlowModel(responses=[AIMessage(content="settled")]).ainvoke("started inside")
        else:
            await node_ended.wait()
        await _model().ainvoke("a new call, after the node ended")
        detached_done.set()

    async def first(state):
        tasks.append(asyncio.create_task(detached()))
        await asyncio.sleep(0.01)
        return state

    async def second(state):
        node_ended.set()
        await detached_done.wait()
        await _model().ainvoke("a call inside the second node")
        return state

    builder = graph.StateGraph(dict)
    builder.add_node("first", first)
    builder.add_node("second", second)
    builder.add_edge(graph.START, "first")
    builder.add_edge("first", "second")
    builder.add_edge("second", graph.END)
    await builder.compile().ainvoke({}, config={"callbacks": [handler]})
    await asyncio.gather(*tasks)

    spans = in_memory_span_exporter.get_finished_spans()
    by_id = {span.context.span_id: span for span in spans}
    models = [span for span in spans if span.attributes.get("neatlogs.span.kind") == "llm"]
    # From Python 3.11, LangChain itself passes the graph's config into the leftover task and reports
    # its call as part of the graph. Before that nothing says so, and the call is left alone.
    claimed = ["first"] if claimed_first else []
    leftover = ["LangGraph"] if sys.version_info >= (3, 11) else []
    parents = [by_id[span.parent.span_id].name for span in models]
    assert parents == [*claimed, *leftover, "second"]
    assert not handler._spans
