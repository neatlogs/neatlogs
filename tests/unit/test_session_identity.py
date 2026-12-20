"""
Tests that session identity (``neatlogs.session.id``, ``neatlogs.session.name``,
``neatlogs.session.parent_id``) is stamped on the trace ROOT span only, via
``trace()``, ``@span()``, ``identify()``, ``extract_trace_context()``, and
auto-root wrappers, that nested child spans do not carry it, and that
``session_name`` sanitization is fail-open.
"""

import asyncio
from types import SimpleNamespace

import pytest
from opentelemetry import trace

import neatlogs
from neatlogs._wrap_utils import set_neatlogs_provider
from neatlogs.core.context import trace as nl_trace
from neatlogs.core.end_user import END_USER_ID_KEY, END_USER_METADATA_KEY
from neatlogs.core.identity import (
    current_parent_session_id,
    current_session_id,
    current_session_name,
    identify,
)
from neatlogs.core.propagation import extract_trace_context
from neatlogs.core.session import (
    SESSION_ID_KEY,
    SESSION_NAME_KEY,
    SESSION_PARENT_ID_KEY,
    apply_session_attributes,
    sanitize_session_name,
)
from neatlogs.decorators.orchestration import span as neatlogs_span


def _install(tracer_provider):
    trace.set_tracer_provider(tracer_provider)
    set_neatlogs_provider(tracer_provider)


# ---------------------------------------------------------------------------
# Helper-level behavior
# ---------------------------------------------------------------------------


def test_apply_session_attributes_root(tracer_provider, in_memory_span_exporter):
    _install(tracer_provider)
    tracer = trace.get_tracer(__name__)
    with tracer.start_as_current_span("root") as span:
        apply_session_attributes(span, "chat_123", is_root=True)

    spans = in_memory_span_exporter.get_finished_spans()
    assert spans[0].attributes.get(SESSION_ID_KEY) == "chat_123"


def test_apply_session_attributes_non_root_ignored(tracer_provider, in_memory_span_exporter):
    _install(tracer_provider)
    tracer = trace.get_tracer(__name__)
    with tracer.start_as_current_span("child") as span:
        apply_session_attributes(span, "chat_123", is_root=False)

    spans = in_memory_span_exporter.get_finished_spans()
    assert SESSION_ID_KEY not in spans[0].attributes


def test_apply_session_attributes_empty_noop(tracer_provider, in_memory_span_exporter):
    _install(tracer_provider)
    tracer = trace.get_tracer(__name__)
    with tracer.start_as_current_span("root") as span:
        apply_session_attributes(span, None, is_root=True)

    spans = in_memory_span_exporter.get_finished_spans()
    assert SESSION_ID_KEY not in spans[0].attributes


# ---------------------------------------------------------------------------
# @span decorator
# ---------------------------------------------------------------------------


def test_span_decorator_sets_session_on_root(tracer_provider, in_memory_span_exporter):
    _install(tracer_provider)

    @neatlogs_span(kind="WORKFLOW", session_id="chat_123")
    def handle_turn():
        return 42

    handle_turn()

    spans = in_memory_span_exporter.get_finished_spans()
    root = next(s for s in spans if s.name == "handle_turn")
    assert root.attributes.get(SESSION_ID_KEY) == "chat_123"


def test_span_decorator_child_does_not_inherit_session(tracer_provider, in_memory_span_exporter):
    _install(tracer_provider)

    @neatlogs_span(kind="CHAIN")
    def child():
        return 1

    @neatlogs_span(kind="WORKFLOW", session_id="chat_123")
    def handle_turn():
        return child()

    handle_turn()

    spans = in_memory_span_exporter.get_finished_spans()
    root = next(s for s in spans if s.name == "handle_turn")
    leaf = next(s for s in spans if s.name == "child")
    assert root.attributes.get(SESSION_ID_KEY) == "chat_123"
    assert SESSION_ID_KEY not in leaf.attributes


# ---------------------------------------------------------------------------
# trace() context manager
# ---------------------------------------------------------------------------


def test_trace_sets_session_on_root(tracer_provider, in_memory_span_exporter):
    _install(tracer_provider)

    with nl_trace("chat_turn", session_id="chat_123"):
        pass

    spans = in_memory_span_exporter.get_finished_spans()
    root = next(s for s in spans if s.name == "chat_turn")
    assert root.attributes.get(SESSION_ID_KEY) == "chat_123"


# ---------------------------------------------------------------------------
# identify() context (the wrapper-only path)
# ---------------------------------------------------------------------------


def test_identify_context_stamps_root(tracer_provider, in_memory_span_exporter):
    _install(tracer_provider)

    # No per-call args: a trace() inside identify() inherits from context.
    with identify(session_id="ctx_session", end_user_id="ctx_user"):
        with nl_trace("turn"):
            pass

    spans = in_memory_span_exporter.get_finished_spans()
    root = next(s for s in spans if s.name == "turn")
    assert root.attributes.get(SESSION_ID_KEY) == "ctx_session"
    assert root.attributes.get(END_USER_ID_KEY) == "ctx_user"


def test_wrap_context_stamps_workflow_metadata_on_llm_root(
    tracer_provider, in_memory_span_exporter
):
    _install(tracer_provider)

    class OpenAI:
        def __init__(self):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            return SimpleNamespace(
                choices=[],
                usage=None,
                model=kwargs.get("model"),
            )

    client = neatlogs.wrap(
        OpenAI(),
        workflow_name="Copilot chat",
        project_id="project_123",
        project_name="Default project",
        org_id="org_123",
        org_name="Workspace",
        route="/api/v1/copilot/chat",
        surface="copilot",
        mode="fast",
        arbitrary_context="searchable",
        thread_id="thread_123",
    )
    with identify(session_id="session_123", end_user_id="end_user_123"):
        client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
        )

    spans = in_memory_span_exporter.get_finished_spans()
    root = next(s for s in spans if s.parent is None)

    assert root.attributes.get("neatlogs.span.kind") == "llm"
    assert "neatlogs.auto_root" not in root.attributes
    assert "neatlogs.workflow_name" not in root.attributes
    assert root.attributes.get("neatlogs.workflow.workflow_name") == "Copilot chat"
    assert root.attributes.get("neatlogs.workflow.project_id") == "project_123"
    assert root.attributes.get("neatlogs.workflow.project_name") == "Default project"
    assert root.attributes.get("neatlogs.workflow.org_id") == "org_123"
    assert root.attributes.get("neatlogs.workflow.org_name") == "Workspace"
    assert root.attributes.get("neatlogs.workflow.route") == "/api/v1/copilot/chat"
    assert root.attributes.get("neatlogs.workflow.surface") == "copilot"
    assert root.attributes.get("neatlogs.workflow.mode") == "fast"
    assert root.attributes.get("neatlogs.workflow.arbitrary_context") == "searchable"
    assert root.attributes.get("neatlogs.workflow.thread_id") == "thread_123"
    assert root.attributes.get(SESSION_ID_KEY) == "session_123"
    assert root.attributes.get(END_USER_ID_KEY) == "end_user_123"
    assert "neatlogs.session.user_id" not in root.attributes
    assert "neatlogs.session.thread_id" not in root.attributes


def test_percall_arg_wins_over_identify(tracer_provider, in_memory_span_exporter):
    _install(tracer_provider)

    with identify(session_id="ctx_session", end_user_id="ctx_user"):
        with nl_trace("turn", session_id="explicit_session"):
            pass

    spans = in_memory_span_exporter.get_finished_spans()
    root = next(s for s in spans if s.name == "turn")
    # explicit per-call session wins; end-user still inherited from context.
    assert root.attributes.get(SESSION_ID_KEY) == "explicit_session"
    assert root.attributes.get(END_USER_ID_KEY) == "ctx_user"


def test_identify_restores_on_exit(tracer_provider, in_memory_span_exporter):
    _install(tracer_provider)

    with identify(session_id="ctx_session"):
        pass
    # Outside the block, a new trace must NOT carry the session.
    with nl_trace("after"):
        pass

    spans = in_memory_span_exporter.get_finished_spans()
    root = next(s for s in spans if s.name == "after")
    assert SESSION_ID_KEY not in root.attributes


# ---------------------------------------------------------------------------
# Span-processor fallback: identify() reaches ANY root span, including framework
# auto-roots (langchain, openai-agents, strands, ...) whose roots do NOT stamp
# identity themselves. NeatlogsSpanProcessor.on_start fills it in as a fallback;
# explicit trace()/@span values still override.
# ---------------------------------------------------------------------------


def _provider_with_neatlogs_processor():
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from neatlogs.core.span_processor import NeatlogsSpanProcessor

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(NeatlogsSpanProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


def test_processor_stamps_identify_on_bare_framework_root():
    """A root span created WITHOUT explicit identity (e.g. a framework auto-root)
    picks up identify()'s session + end-user via the processor fallback."""
    provider, exporter = _provider_with_neatlogs_processor()
    _install(provider)
    tracer = trace.get_tracer(__name__)

    with identify(session_id="conv_fw", end_user_id="u_fw"):
        # Mimic a framework auto-root: a plain root span, no apply_* call.
        root = tracer.start_span("LangGraph", attributes={"neatlogs.span.kind": "workflow"})
        root.end()

    root = next(s for s in exporter.get_finished_spans() if s.name == "LangGraph")
    assert root.attributes.get(SESSION_ID_KEY) == "conv_fw"
    assert root.attributes.get(END_USER_ID_KEY) == "u_fw"


def test_processor_stamps_wrap_context_metadata_on_framework_root():
    provider, exporter = _provider_with_neatlogs_processor()
    _install(provider)
    tracer = trace.get_tracer(__name__)

    from neatlogs._wrap_utils import make_wrap_context, with_wrap_context

    class Framework:
        def run(self):
            root = tracer.start_span("LangGraph", attributes={"neatlogs.span.kind": "workflow"})
            root.end()

    wrapped = with_wrap_context(
        Framework(),
        make_wrap_context(
            {
                "project_id": "project_fw",
                "route": "/framework",
                "surface": "agent",
                "user_id": "user_fw",
                "thread_id": "thread_fw",
            }
        ),
    )
    with identify(session_id="framework_session"):
        wrapped.run()

    root = next(s for s in exporter.get_finished_spans() if s.name == "LangGraph")
    assert "neatlogs.workflow_name" not in root.attributes
    assert root.attributes.get("neatlogs.workflow.project_id") == "project_fw"
    assert root.attributes.get("neatlogs.workflow.route") == "/framework"
    assert root.attributes.get("neatlogs.workflow.surface") == "agent"
    assert root.attributes.get("neatlogs.workflow.user_id") == "user_fw"
    assert root.attributes.get("neatlogs.workflow.thread_id") == "thread_fw"
    assert root.attributes.get(SESSION_ID_KEY) == "framework_session"
    assert "neatlogs.session.user_id" not in root.attributes
    assert "neatlogs.session.thread_id" not in root.attributes


def test_processor_skips_child_spans():
    """The processor fallback stamps only roots; child spans never carry identity."""
    provider, exporter = _provider_with_neatlogs_processor()
    _install(provider)
    tracer = trace.get_tracer(__name__)

    with identify(session_id="conv_fw"):
        with tracer.start_as_current_span("root", attributes={"neatlogs.span.kind": "workflow"}):
            with tracer.start_as_current_span("child", attributes={"neatlogs.span.kind": "LLM"}):
                pass

    child = next(s for s in exporter.get_finished_spans() if s.name == "child")
    assert SESSION_ID_KEY not in child.attributes


def test_processor_noop_without_identify():
    """No active identify() → the processor adds no session attribute (no phantom)."""
    provider, exporter = _provider_with_neatlogs_processor()
    _install(provider)
    tracer = trace.get_tracer(__name__)

    with tracer.start_as_current_span("bare", attributes={"neatlogs.span.kind": "workflow"}):
        pass

    root = next(s for s in exporter.get_finished_spans() if s.name == "bare")
    assert SESSION_ID_KEY not in root.attributes
    assert SESSION_NAME_KEY not in root.attributes
    assert SESSION_PARENT_ID_KEY not in root.attributes


# ---------------------------------------------------------------------------
# First-class session_name & parent_session_id (NL-2458)
# ---------------------------------------------------------------------------


def test_public_identity_accessors_exported():
    assert neatlogs.current_session_name is current_session_name
    assert neatlogs.current_parent_session_id is current_parent_session_id
    assert current_session_name() is None
    assert current_parent_session_id() is None


def test_identify_positional_backward_compatibility(tracer_provider, in_memory_span_exporter):
    """Existing positional identify(session_id, end_user_id, end_user_metadata) calls work unchanged."""
    _install(tracer_provider)

    with identify("s_pos", "u_pos", {"plan": "pro"}):
        assert current_session_id() == "s_pos"
        assert current_session_name() is None
        assert current_parent_session_id() is None
        with nl_trace("pos_turn"):
            pass

    root = next(s for s in in_memory_span_exporter.get_finished_spans() if s.name == "pos_turn")
    assert root.attributes.get(SESSION_ID_KEY) == "s_pos"
    assert root.attributes.get(END_USER_ID_KEY) == "u_pos"
    assert '"plan": "pro"' in (root.attributes.get(END_USER_METADATA_KEY) or "")
    assert SESSION_NAME_KEY not in root.attributes
    assert SESSION_PARENT_ID_KEY not in root.attributes


def test_trace_sets_session_name_and_parent_on_root_only(tracer_provider, in_memory_span_exporter):
    _install(tracer_provider)

    with nl_trace(
        "root_turn",
        session_id="sess_child",
        session_name="Investigate checkout bug",
        parent_session_id="sess_parent",
    ):
        with nl_trace(
            "child_step",
            session_id="ignored_child",
            session_name="Ignored child title",
            parent_session_id="ignored_parent",
        ):
            pass

    spans = in_memory_span_exporter.get_finished_spans()
    root = next(s for s in spans if s.name == "root_turn")
    child = next(s for s in spans if s.name == "child_step")

    assert root.attributes.get(SESSION_ID_KEY) == "sess_child"
    assert root.attributes.get(SESSION_NAME_KEY) == "Investigate checkout bug"
    assert root.attributes.get(SESSION_PARENT_ID_KEY) == "sess_parent"

    assert SESSION_ID_KEY not in child.attributes
    assert SESSION_NAME_KEY not in child.attributes
    assert SESSION_PARENT_ID_KEY not in child.attributes


def test_trace_auto_root_stamps_session_name_on_auto_root_not_child(
    monkeypatch, tracer_provider, in_memory_span_exporter
):
    monkeypatch.setenv("NEATLOGS_AUTO_ROOT", "true")
    _install(tracer_provider)

    with nl_trace(
        "tool_op",
        kind="TOOL",
        session_id="sess_tool",
        session_name="Tool run title",
        parent_session_id="sess_parent",
    ):
        pass

    spans = in_memory_span_exporter.get_finished_spans()
    auto_root = next(s for s in spans if s.parent is None)
    child = next(s for s in spans if s.name == "tool_op")

    assert auto_root.attributes.get("neatlogs.auto_root") is True
    assert auto_root.attributes.get(SESSION_ID_KEY) == "sess_tool"
    assert auto_root.attributes.get(SESSION_NAME_KEY) == "Tool run title"
    assert auto_root.attributes.get(SESSION_PARENT_ID_KEY) == "sess_parent"

    assert SESSION_ID_KEY not in child.attributes
    assert SESSION_NAME_KEY not in child.attributes
    assert SESSION_PARENT_ID_KEY not in child.attributes


def test_span_decorator_sets_session_name_and_parent_on_root_only(
    tracer_provider, in_memory_span_exporter
):
    _install(tracer_provider)

    @neatlogs_span(
        kind="CHAIN",
        session_id="ignored_child",
        session_name="Child title ignored",
        parent_session_id="ignored_parent",
    )
    def child_step():
        return "ok"

    @neatlogs_span(
        kind="WORKFLOW",
        session_id="sess_wf",
        session_name="Billing triage",
        parent_session_id="sess_root",
    )
    def handle_workflow():
        return child_step()

    assert handle_workflow() == "ok"

    spans = in_memory_span_exporter.get_finished_spans()
    root = next(s for s in spans if s.name == "handle_workflow")
    child = next(s for s in spans if s.name == "child_step")

    assert root.attributes.get(SESSION_ID_KEY) == "sess_wf"
    assert root.attributes.get(SESSION_NAME_KEY) == "Billing triage"
    assert root.attributes.get(SESSION_PARENT_ID_KEY) == "sess_root"

    assert SESSION_ID_KEY not in child.attributes
    assert SESSION_NAME_KEY not in child.attributes
    assert SESSION_PARENT_ID_KEY not in child.attributes


@pytest.mark.asyncio
async def test_span_decorator_async_and_generators_stamp_root_only(
    tracer_provider, in_memory_span_exporter
):
    _install(tracer_provider)

    @neatlogs_span(
        kind="WORKFLOW",
        session_id="sess_async",
        session_name="Async workflow",
        parent_session_id="parent_async",
    )
    async def async_root():
        return 1

    @neatlogs_span(
        kind="WORKFLOW",
        session_id="sess_gen",
        session_name="Sync gen workflow",
        parent_session_id="parent_gen",
    )
    def gen_root():
        yield "a"
        yield "b"

    @neatlogs_span(
        kind="WORKFLOW",
        session_id="sess_agen",
        session_name="Async gen workflow",
        parent_session_id="parent_agen",
    )
    async def agen_root():
        yield "x"

    @neatlogs_span(
        kind="MCP_TOOL",
        tool_name="lookup",
        session_id="sess_mcp",
        session_name="MCP lookup session",
        parent_session_id="parent_mcp",
    )
    async def mcp_root():
        return {"ok": True}

    assert await async_root() == 1
    assert list(gen_root()) == ["a", "b"]
    assert [c async for c in agen_root()] == ["x"]
    assert await mcp_root() == {"ok": True}

    by_name = {s.name: s for s in in_memory_span_exporter.get_finished_spans()}
    assert by_name["async_root"].attributes.get(SESSION_NAME_KEY) == "Async workflow"
    assert by_name["async_root"].attributes.get(SESSION_PARENT_ID_KEY) == "parent_async"
    assert by_name["gen_root"].attributes.get(SESSION_NAME_KEY) == "Sync gen workflow"
    assert by_name["gen_root"].attributes.get(SESSION_PARENT_ID_KEY) == "parent_gen"
    assert by_name["agen_root"].attributes.get(SESSION_NAME_KEY) == "Async gen workflow"
    assert by_name["agen_root"].attributes.get(SESSION_PARENT_ID_KEY) == "parent_agen"
    assert by_name["mcp_root.tool"].attributes.get(SESSION_ID_KEY) == "sess_mcp"
    assert by_name["mcp_root.tool"].attributes.get(SESSION_NAME_KEY) == "MCP lookup session"
    assert by_name["mcp_root.tool"].attributes.get(SESSION_PARENT_ID_KEY) == "parent_mcp"


def test_span_auto_root_tool_stamps_session_name_on_auto_root_only(
    monkeypatch, tracer_provider, in_memory_span_exporter
):
    monkeypatch.setenv("NEATLOGS_AUTO_ROOT", "true")
    _install(tracer_provider)

    @neatlogs_span(
        kind="TOOL",
        name="standalone_tool",
        session_id="sess_t",
        session_name="Tool workflow",
        parent_session_id="parent_t",
    )
    def run_tool():
        return "done"

    assert run_tool() == "done"

    spans = in_memory_span_exporter.get_finished_spans()
    root = next(s for s in spans if s.parent is None)
    tool = next(s for s in spans if s.name == "standalone_tool")

    assert root.attributes.get("neatlogs.auto_root") is True
    assert root.attributes.get(SESSION_ID_KEY) == "sess_t"
    assert root.attributes.get(SESSION_NAME_KEY) == "Tool workflow"
    assert root.attributes.get(SESSION_PARENT_ID_KEY) == "parent_t"

    assert SESSION_ID_KEY not in tool.attributes
    assert SESSION_NAME_KEY not in tool.attributes
    assert SESSION_PARENT_ID_KEY not in tool.attributes


def test_identify_stamps_wrap_llm_root_and_auto_root_workflow(
    monkeypatch, tracer_provider, in_memory_span_exporter
):
    monkeypatch.setenv("NEATLOGS_AUTO_ROOT", "true")
    _install(tracer_provider)

    class OpenAI:
        def __init__(self):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
            self.embeddings = SimpleNamespace(create=self._embed)

        def _create(self, **kwargs):
            return SimpleNamespace(choices=[], usage=None, model=kwargs.get("model"))

        def _embed(self, **kwargs):
            return SimpleNamespace(data=[], usage=None, model=kwargs.get("model"))

    client = neatlogs.wrap(OpenAI())

    with identify(
        session_id="wrap_s1",
        session_name="Copilot planning",
        parent_session_id="wrap_parent",
    ):
        client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
        )
        client.embeddings.create(model="text-embedding-3-small", input="hello")

    spans = in_memory_span_exporter.get_finished_spans()
    roots = [s for s in spans if s.parent is None]
    children = [s for s in spans if s.parent is not None]

    # One root is the parentless LLM root; the other is the auto-root WORKFLOW wrapping embedding.
    assert len(roots) == 2
    assert len(children) >= 1
    for root in roots:
        assert root.attributes.get(SESSION_ID_KEY) == "wrap_s1"
        assert root.attributes.get(SESSION_NAME_KEY) == "Copilot planning"
        assert root.attributes.get(SESSION_PARENT_ID_KEY) == "wrap_parent"
    for child in children:
        assert SESSION_ID_KEY not in child.attributes
        assert SESSION_NAME_KEY not in child.attributes
        assert SESSION_PARENT_ID_KEY not in child.attributes


def test_percall_session_name_and_parent_win_over_identify():
    provider, exporter = _provider_with_neatlogs_processor()
    _install(provider)

    with identify(
        session_id="ctx_s",
        session_name="Context Title",
        parent_session_id="ctx_parent",
    ):
        with nl_trace(
            "override_turn",
            session_name="Explicit Title",
            parent_session_id="explicit_parent",
        ):
            pass

    root = next(s for s in exporter.get_finished_spans() if s.name == "override_turn")
    assert root.attributes.get(SESSION_ID_KEY) == "ctx_s"
    assert root.attributes.get(SESSION_NAME_KEY) == "Explicit Title"
    assert root.attributes.get(SESSION_PARENT_ID_KEY) == "explicit_parent"


def test_nested_identify_session_id_change_resets_session_name_and_restores(
    tracer_provider, in_memory_span_exporter
):
    _install(tracer_provider)

    with identify(session_id="parent_s", session_name="Parent Title", end_user_id="u1"):
        assert current_session_id() == "parent_s"
        assert current_session_name() == "Parent Title"

        # Switching session_id without session_name MUST clear _session_name
        with identify(session_id="child_s", parent_session_id="parent_s"):
            assert current_session_id() == "child_s"
            assert current_session_name() is None
            assert current_parent_session_id() == "parent_s"
            with nl_trace("child_turn"):
                pass

        # Restored on exit
        assert current_session_id() == "parent_s"
        assert current_session_name() == "Parent Title"
        assert current_parent_session_id() is None

        # Switching session_id WITH explicit session_name sets the new title
        with identify(session_id="child_s2", session_name="Child Title"):
            assert current_session_id() == "child_s2"
            assert current_session_name() == "Child Title"
            with nl_trace("child_turn_named"):
                pass

        assert current_session_id() == "parent_s"
        assert current_session_name() == "Parent Title"
        with nl_trace("parent_turn_after"):
            pass

    assert current_session_id() is None
    assert current_session_name() is None
    assert current_parent_session_id() is None

    by_name = {s.name: s for s in in_memory_span_exporter.get_finished_spans()}
    assert by_name["child_turn"].attributes.get(SESSION_ID_KEY) == "child_s"
    assert SESSION_NAME_KEY not in by_name["child_turn"].attributes
    assert by_name["child_turn"].attributes.get(SESSION_PARENT_ID_KEY) == "parent_s"

    assert by_name["child_turn_named"].attributes.get(SESSION_ID_KEY) == "child_s2"
    assert by_name["child_turn_named"].attributes.get(SESSION_NAME_KEY) == "Child Title"

    assert by_name["parent_turn_after"].attributes.get(SESSION_ID_KEY) == "parent_s"
    assert by_name["parent_turn_after"].attributes.get(SESSION_NAME_KEY) == "Parent Title"
    assert SESSION_PARENT_ID_KEY not in by_name["parent_turn_after"].attributes


def test_nested_identify_preserves_session_name_when_session_id_omitted_or_same(
    tracer_provider, in_memory_span_exporter
):
    _install(tracer_provider)

    with identify(session_id="s1", session_name="Stable Title", end_user_id="u1"):
        with identify(end_user_id="u2"):
            assert current_session_id() == "s1"
            assert current_session_name() == "Stable Title"
            with nl_trace("end_user_override_turn"):
                pass

        with identify(session_id="s1", end_user_id="u3"):
            assert current_session_id() == "s1"
            assert current_session_name() == "Stable Title"
            with nl_trace("same_session_turn"):
                pass

    by_name = {s.name: s for s in in_memory_span_exporter.get_finished_spans()}
    assert by_name["end_user_override_turn"].attributes.get(SESSION_NAME_KEY) == "Stable Title"
    assert by_name["end_user_override_turn"].attributes.get(END_USER_ID_KEY) == "u2"
    assert by_name["same_session_turn"].attributes.get(SESSION_NAME_KEY) == "Stable Title"
    assert by_name["same_session_turn"].attributes.get(END_USER_ID_KEY) == "u3"


def test_nested_identify_restores_session_name_on_exception():
    with identify(session_id="parent_s", session_name="Parent Title"):
        with pytest.raises(RuntimeError, match="boom"):
            with identify(session_id="child_s"):
                assert current_session_name() is None
                raise RuntimeError("boom")
        assert current_session_id() == "parent_s"
        assert current_session_name() == "Parent Title"
    assert current_session_name() is None


def test_extract_trace_context_binds_session_name_and_parent(
    tracer_provider, in_memory_span_exporter
):
    _install(tracer_provider)

    # Empty carrier -> next span is a root and stamps extracted session metadata
    with extract_trace_context(
        {},
        session_id="ext_s",
        session_name="Extracted session",
        parent_session_id="ext_parent",
    ):
        assert current_session_id() == "ext_s"
        assert current_session_name() == "Extracted session"
        assert current_parent_session_id() == "ext_parent"
        with nl_trace("extracted_root"):
            pass

    assert current_session_id() is None
    assert current_session_name() is None
    assert current_parent_session_id() is None

    root = next(
        s for s in in_memory_span_exporter.get_finished_spans() if s.name == "extracted_root"
    )
    assert root.attributes.get(SESSION_ID_KEY) == "ext_s"
    assert root.attributes.get(SESSION_NAME_KEY) == "Extracted session"
    assert root.attributes.get(SESSION_PARENT_ID_KEY) == "ext_parent"


def test_extract_trace_context_remote_traceparent_binds_and_resets_nested():
    remote_tp = "00-11111111111111111111111111111111-2222222222222222-01"
    with identify(session_id="outer_s", session_name="Outer Title"):
        with extract_trace_context(
            {"traceparent": remote_tp},
            session_id="remote_s",
            parent_session_id="outer_s",
        ):
            assert current_session_id() == "remote_s"
            assert current_session_name() is None
            assert current_parent_session_id() == "outer_s"
        assert current_session_id() == "outer_s"
        assert current_session_name() == "Outer Title"
        assert current_parent_session_id() is None


def test_processor_stamps_session_name_and_parent_on_bare_framework_root_only():
    provider, exporter = _provider_with_neatlogs_processor()
    _install(provider)
    tracer = trace.get_tracer(__name__)

    with identify(
        session_id="conv_fw",
        session_name="  Framework\n\tTitle  ",
        parent_session_id="conv_parent",
    ):
        with tracer.start_as_current_span("fw_root", attributes={"neatlogs.span.kind": "workflow"}):
            with tracer.start_as_current_span("fw_child", attributes={"neatlogs.span.kind": "LLM"}):
                pass

    by_name = {s.name: s for s in exporter.get_finished_spans()}
    assert by_name["fw_root"].attributes.get(SESSION_ID_KEY) == "conv_fw"
    assert by_name["fw_root"].attributes.get(SESSION_NAME_KEY) == "Framework Title"
    assert by_name["fw_root"].attributes.get(SESSION_PARENT_ID_KEY) == "conv_parent"

    assert SESSION_ID_KEY not in by_name["fw_child"].attributes
    assert SESSION_NAME_KEY not in by_name["fw_child"].attributes
    assert SESSION_PARENT_ID_KEY not in by_name["fw_child"].attributes


@pytest.mark.asyncio
async def test_identify_session_name_isolated_across_concurrent_tasks():
    async def worker(sid: str, sname: str, pid: str):
        with identify(session_id=sid, session_name=sname, parent_session_id=pid):
            await asyncio.sleep(0)
            return (
                current_session_id(),
                current_session_name(),
                current_parent_session_id(),
            )

    r1, r2 = await asyncio.gather(
        worker("s1", "Task One", "p1"),
        worker("s2", "Task Two", "p2"),
    )
    assert r1 == ("s1", "Task One", "p1")
    assert r2 == ("s2", "Task Two", "p2")
    assert current_session_name() is None


# ---------------------------------------------------------------------------
# Fail-open session_name sanitizer tests
# ---------------------------------------------------------------------------


def test_sanitize_session_name_strips_controls_and_bidi():
    raw = (
        "\x00\x01\x07\x08\x0e\x1f\x7f"
        "\x80\x85\x9f"
        "\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
        "Hello\t\r\n   World\x1b"
    )
    cleaned = sanitize_session_name(raw)
    assert cleaned == "Hello World"
    assert all(ord(ch) >= 0x20 and ord(ch) != 0x7F for ch in cleaned)


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "",
        "   ",
        "\t\r\n\x0b\x0c",
        "\x00\x01\x7f\x80\x9f\u200e\u202e\u2066\u061c",
        "   \x00  \u202e \n\t  ",
    ],
)
def test_sanitize_session_name_omits_empty_or_control_only(
    raw, tracer_provider, in_memory_span_exporter
):
    assert sanitize_session_name(raw) is None

    _install(tracer_provider)
    with nl_trace("empty_title_turn", session_id="s1", session_name=raw):
        pass
    root = next(
        s for s in in_memory_span_exporter.get_finished_spans() if s.name == "empty_title_turn"
    )
    assert root.attributes.get(SESSION_ID_KEY) == "s1"
    assert SESSION_NAME_KEY not in root.attributes


def test_sanitize_session_name_caps_255_unicode_code_points():
    assert sanitize_session_name("a" * 300) == "a" * 255
    # Emoji are 4 UTF-8 bytes / 2 UTF-16 code units each, but 1 Unicode code point.
    emojis = "\U0001f680" * 300
    cleaned = sanitize_session_name(emojis)
    assert cleaned == "\U0001f680" * 255
    assert len(cleaned) == 255

    # Trailing space after truncation is stripped cleanly.
    boundary_space = "x" * 254 + " tail"
    assert sanitize_session_name(boundary_space) == "x" * 254

    # Adversarial huge input is bounded before regex execution.
    huge = "A" * 200_000
    assert sanitize_session_name(huge) == "A" * 255


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Fix sk-proj-1234567890abcdef1234 bug", "Fix [REDACTED] bug"),
        ("sk-ant-api03-1234567890abcdef", "[REDACTED]"),
        ("Auth Bearer abcdefgh1234567890+/= call", "Auth [REDACTED] call"),
        ("header bearer abcdefgh1234567890", "header [REDACTED]"),
        (
            "JWT eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcdefghij123456 end",
            "JWT [REDACTED] end",
        ),
        ("Key -----BEGIN PRIVATE KEY----- leak", "Key [REDACTED] leak"),
        ("Key -----BEGIN RSA PRIVATE KEY----- leak", "Key [REDACTED] leak"),
        (
            "-----BEGIN EC PRIVATE KEY-----\nMHcCAQEEI1234567890abcdef123456\n-----END EC PRIVATE KEY----- ok",
            "[REDACTED] ok",
        ),
        (
            "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQAAAAAAAAAB",
            "[REDACTED]",
        ),
        ("key nli_1234567890ab", "key [REDACTED]"),
        ("key nlsa_1234567890ab", "key [REDACTED]"),
        ("key nloa_1234567890ab", "key [REDACTED]"),
        ("key nlor_1234567890ab", "key [REDACTED]"),
        ("key nldc_1234567890ab", "key [REDACTED]"),
        ("key nlpk_1234567890ab", "key [REDACTED]"),
        ("key nlac_1234567890ab", "key [REDACTED]"),
        ("key nlw_1234567890ab", "key [REDACTED]"),
        ("aws AKIAIOSFODNN7EXAMPLE key", "aws [REDACTED] key"),
        ("gh ghp_12345678901234567890", "gh [REDACTED]"),
        ("gh gho_12345678901234567890", "gh [REDACTED]"),
        ("gh ghu_12345678901234567890", "gh [REDACTED]"),
        ("gh ghs_12345678901234567890", "gh [REDACTED]"),
        ("gh ghr_12345678901234567890", "gh [REDACTED]"),
        # Control / bidi chars hidden inside a secret must not evade redaction.
        ("sk-\x00\u200e1234567890abcdef", "[REDACTED]"),
        # Normal English words containing "sk-" must not false-positive.
        ("task-implementation-plan-2026", "task-implementation-plan-2026"),
        ("risk-assessment-2026-q4", "risk-assessment-2026-q4"),
    ],
)
def test_sanitize_session_name_scrubs_secrets(raw, expected):
    assert sanitize_session_name(raw) == expected


def test_sanitize_session_name_scrubs_secret_straddling_255_boundary():
    straddling_key = "a" * 244 + " sk-1234567890abcdef1234"
    cleaned = sanitize_session_name(straddling_key)
    assert cleaned == "a" * 244 + " [REDACTED]"
    assert "sk-" not in cleaned

    long_jwt = "Debug: " + "eyJ" + "a" * 120 + "." + "b" * 120 + "." + "c" * 30
    cleaned_jwt = sanitize_session_name(long_jwt)
    assert cleaned_jwt == "Debug: [REDACTED]"


def test_session_attributes_fail_open_on_faulty_inputs_and_span():
    """Faulty object coercion or span.set_attribute failure never raises into user code."""

    class BrokenStr:
        def __str__(self):
            raise RuntimeError("str failed")

        def __bool__(self):
            raise RuntimeError("bool failed")

    class FailingSpan:
        def __init__(self):
            self.written = {}

        def set_attribute(self, key, value):
            if key == SESSION_ID_KEY:
                raise RuntimeError("exporter attr fault")
            self.written[key] = value

    assert sanitize_session_name(BrokenStr()) is None

    faulty_span = FailingSpan()
    # SESSION_ID_KEY raises, yet SESSION_NAME_KEY and SESSION_PARENT_ID_KEY still stamp cleanly.
    apply_session_attributes(
        faulty_span,
        "s1",
        is_root=True,
        session_name="Safe Title",
        parent_session_id="parent_1",
    )
    assert faulty_span.written == {
        SESSION_NAME_KEY: "Safe Title",
        SESSION_PARENT_ID_KEY: "parent_1",
    }

    # BrokenStr on all fields never raises.
    apply_session_attributes(
        faulty_span,
        BrokenStr(),  # type: ignore[arg-type]
        is_root=True,
        session_name=BrokenStr(),  # type: ignore[arg-type]
        parent_session_id=BrokenStr(),  # type: ignore[arg-type]
    )


def test_unified_attribute_processor_preserves_session_name_and_parent():
    import json
    from pathlib import Path

    from opentelemetry.trace import SpanKind

    from neatlogs.core.attribute_processor import UnifiedAttributeProcessor

    mapping_path = Path(neatlogs.__file__).resolve().parent / "config" / "attribute-mapping.json"
    proc = UnifiedAttributeProcessor(
        mapping_config=json.loads(mapping_path.read_text(encoding="utf-8")),
        debug=False,
    )
    span = SimpleNamespace(
        kind=SpanKind.INTERNAL,
        name="workflow_root",
        attributes={
            "openinference.span.kind": "WORKFLOW",
            SESSION_ID_KEY: "s_1",
            SESSION_NAME_KEY: "Billing review",
            SESSION_PARENT_ID_KEY: "s_parent",
        },
        resource=SimpleNamespace(attributes={}),
        instrumentation_scope=None,
        events=[],
        start_time=0,
        end_time=1_000_000,
        context=SimpleNamespace(trace_id=1, span_id=2),
    )
    out = proc.process(span)
    assert out[SESSION_ID_KEY] == "s_1"
    assert out[SESSION_NAME_KEY] == "Billing review"
    assert out[SESSION_PARENT_ID_KEY] == "s_parent"
