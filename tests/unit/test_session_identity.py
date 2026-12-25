"""
Tests that session identity (``neatlogs.session.id``, ``neatlogs.session.name``,
``neatlogs.session.parent_id``) is stamped on the trace ROOT span only, via
``trace()``, ``@span()``, ``identify()``, ``extract_trace_context()``, and
auto-root wrappers, that nested child spans do not carry it, and that
``session_name`` sanitization is fail-open.
"""

import asyncio
import contextvars
import time
from types import MappingProxyType, SimpleNamespace

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import neatlogs
from neatlogs._wrap_utils import (
    _has_active_recording_parent,
    _neatlogs_root_kwargs,
    set_neatlogs_provider,
)
from neatlogs.core.byte_limited_exporter import ByteLimitedSpanExporter
from neatlogs.core.context import trace as nl_trace
from neatlogs.core.end_user import END_USER_ID_KEY, END_USER_METADATA_KEY
from neatlogs.core.identity import (
    current_parent_session_id,
    current_session_id,
    current_session_name,
    identify,
)
from neatlogs.core.masking_exporter import MaskingSpanExporter
from neatlogs.core.propagation import extract_trace_context
from neatlogs.core.session import (
    SESSION_ID_KEY,
    SESSION_NAME_KEY,
    SESSION_PARENT_ID_KEY,
    _redact_pem_private_keys,
    apply_session_attributes,
    sanitize_session_name,
    sanitize_session_snapshot,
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
        ("Key -----BEGIN " + "PRIVATE KEY----- leak", "Key [REDACTED]"),
        ("Key -----BEGIN " + "RSA PRIVATE KEY----- leak", "Key [REDACTED]"),
        ("Key -----BEGIN " + "PRIVATE KEY-----", "Key [REDACTED]"),
        (
            "Key -----BEGIN "
            + "PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG\n-----END "
            + "PRIVATE KEY----- ok",
            "Key [REDACTED] ok",
        ),
        (
            "-----BEGIN EC PRIVATE KEY-----\nMHcCAQEEI1234567890abcdef123456\n-----END EC PRIVATE KEY----- ok",
            "[REDACTED] ok",
        ),
        (
            "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQAAAAAAAAAB",
            "[REDACTED]",
        ),
        # Unclosed short (<24-char) PEM body, unclosed RFC 1421 encrypted PEM, and truncated header.
        ("-----BEGIN " + "RSA PRIVATE KEY-----\nMIIE1234", "[REDACTED]"),
        (
            "Key -----BEGIN "
            + "RSA PRIVATE KEY-----\nProc-Type: 4,ENCRYPTED\n"
            + "DEK-Info: AES-128-CBC,0123456789ABCDEF\n\nMIIEshort",
            "Key [REDACTED]",
        ),
        (
            "-----BEGIN "
            + "RSA PRIVATE KEY-----\nProc-Type: 4,ENCRYPTED\n"
            + "DEK-Info: AES-128-CBC,0123456789ABCDEF\nMIIE\n-----END "
            + "RSA PRIVATE KEY----- ok",
            "[REDACTED] ok",
        ),
        ("Title -----BEGIN " + "RSA PRIVATE", "Title [REDACTED]"),
        ("Title -----BEGIN " + "PRIVATE KEY---", "Title [REDACTED]"),
        ("Title -----BEGIN " + "EC-DSA PRIVATE", "Title [REDACTED]"),
        # Public PEM headers are not private keys and must not false-positive; a
        # subsequent private key banner on the same line still redacts cleanly.
        ("Check -----BEGIN PUBLIC KEY----- ok", "Check -----BEGIN PUBLIC KEY----- ok"),
        (
            "-----BEGIN PUBLIC KEY----- TEST -----BEGIN " + "PRIVATE KEY----- secret",
            "-----BEGIN PUBLIC KEY----- TEST [REDACTED]",
        ),
        # 2-segment / truncated JWTs, AWS ASIA, GitHub fine-grained PAT, Slack tokens.
        ("JWT eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0 end", "JWT [REDACTED] end"),
        ("JWT eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.partial", "JWT [REDACTED]"),
        ("aws ASIAIOSFODNN7EXAMPLE key", "aws [REDACTED] key"),
        (
            "gh github_pat_11ABCDEFG0123456789_abcdef0123456789",
            "gh [REDACTED]",
        ),
        ("slack xoxb-1234567890-1234567890-abcdef123456", "slack [REDACTED]"),
        ("slack xoxp-1234567890-abcdef", "slack [REDACTED]"),
        ("slack xoxa-1234567890-abcdef", "slack [REDACTED]"),
        ("slack xoxr-1234567890-abcdef", "slack [REDACTED]"),
        ("slack xoxs-1234567890-abcdef", "slack [REDACTED]"),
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
        # Control / bidi / zero-width / surrogate chars hidden inside a secret must not evade redaction.
        ("sk-\x00\u200e1234567890abcdef", "[REDACTED]"),
        ("sk-" + "\u200bproj-1234567890abcdef", "[REDACTED]"),
        ("sk-" + "\u00ad\u200c\u200d\u2060\ufeffproj-1234567890abcdef", "[REDACTED]"),
        ("sk-" + "\x1fproj-1234567890abcdef", "[REDACTED]"),
        ("sk-" + "\ud800proj-1234567890abcdef", "[REDACTED]"),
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


# ---------------------------------------------------------------------------
# Round 2 hardening: isolated mode, per-call overrides with processor,
# linear-time sanitizer edge cases, and ended-parent guards (NL-2458)
# ---------------------------------------------------------------------------


def _install_isolated_with_processor():
    """Install a foreign host provider as OTel global and a private Neatlogs
    provider with NeatlogsSpanProcessor so _isolation_active() is True."""
    host_exporter = InMemorySpanExporter()
    host_provider = TracerProvider()
    host_provider.add_span_processor(SimpleSpanProcessor(host_exporter))
    trace.set_tracer_provider(host_provider)

    private_provider, private_exporter = _provider_with_neatlogs_processor()
    set_neatlogs_provider(private_provider)
    return host_provider, host_exporter, private_provider, private_exporter


@pytest.mark.asyncio
async def test_isolated_provider_with_processor_stamps_roots_only(monkeypatch):
    """Production-realistic NeatlogsSpanProcessor + isolated private provider
    across trace(), @span(kind='WORKFLOW'), @span(kind='TOOL') auto-root, and
    @span(kind='MCP_TOOL', session_name=...) child non-stamping."""
    monkeypatch.setenv("NEATLOGS_AUTO_ROOT", "true")
    host_provider, host_exporter, private_provider, private_exporter = (
        _install_isolated_with_processor()
    )
    try:
        host_tracer = host_provider.get_tracer("foreign.host")

        @neatlogs_span(
            kind="MCP_TOOL",
            tool_name="child_mcp_sync",
            session_id="ignored_mcp_sid",
            session_name="Ignored MCP Title",
            parent_session_id="ignored_mcp_parent",
        )
        def child_mcp_sync():
            return {"ok": True}

        @neatlogs_span(
            kind="MCP_TOOL",
            tool_name="child_mcp_async",
            session_id="ignored_amcp_sid",
            session_name="Ignored Async MCP Title",
            parent_session_id="ignored_amcp_parent",
        )
        async def child_mcp_async():
            return {"ok": True}

        @neatlogs_span(
            kind="WORKFLOW",
            session_id="iso_wf_s",
            session_name="Isolated Workflow",
            parent_session_id="iso_wf_parent",
        )
        async def isolated_workflow():
            child_mcp_sync()
            return await child_mcp_async()

        @neatlogs_span(
            kind="TOOL",
            name="iso_standalone_tool",
            session_id="iso_tool_s",
            session_name="Isolated Tool Title",
            parent_session_id="iso_tool_parent",
        )
        def isolated_tool():
            return "done"

        with host_tracer.start_as_current_span("host_request"):
            with nl_trace(
                "iso_trace_root",
                session_id="iso_t_s",
                session_name="Isolated Trace",
                parent_session_id="iso_t_parent",
            ):
                with nl_trace(
                    "iso_trace_child",
                    session_id="ignored_t_s",
                    session_name="Ignored Child Trace",
                    parent_session_id="ignored_t_p",
                ):
                    pass

            assert await isolated_workflow() == {"ok": True}
            assert isolated_tool() == "done"

        spans = private_exporter.get_finished_spans()
        by_name = {s.name: s for s in spans}

        # trace() root vs child
        t_root = by_name["iso_trace_root"]
        t_child = by_name["iso_trace_child"]
        assert t_root.parent is None
        assert t_root.attributes.get(SESSION_ID_KEY) == "iso_t_s"
        assert t_root.attributes.get(SESSION_NAME_KEY) == "Isolated Trace"
        assert t_root.attributes.get(SESSION_PARENT_ID_KEY) == "iso_t_parent"
        assert t_child.parent is not None
        assert SESSION_ID_KEY not in t_child.attributes
        assert SESSION_NAME_KEY not in t_child.attributes
        assert SESSION_PARENT_ID_KEY not in t_child.attributes

        # @span(WORKFLOW) root vs @span(MCP_TOOL) sync/async children
        wf_root = by_name["isolated_workflow"]
        mcp_sync = by_name["child_mcp_sync.tool"]
        mcp_async = by_name["child_mcp_async.tool"]
        assert wf_root.parent is None
        assert wf_root.attributes.get(SESSION_ID_KEY) == "iso_wf_s"
        assert wf_root.attributes.get(SESSION_NAME_KEY) == "Isolated Workflow"
        assert wf_root.attributes.get(SESSION_PARENT_ID_KEY) == "iso_wf_parent"
        for child_span in (mcp_sync, mcp_async):
            assert child_span.parent is not None
            assert child_span.parent.span_id == wf_root.context.span_id
            assert SESSION_ID_KEY not in child_span.attributes
            assert SESSION_NAME_KEY not in child_span.attributes
            assert SESSION_PARENT_ID_KEY not in child_span.attributes

        # @span(TOOL) auto-root WORKFLOW vs TOOL child
        tool_child = by_name["iso_standalone_tool"]
        assert tool_child.parent is not None
        auto_root = next(s for s in spans if s.context.span_id == tool_child.parent.span_id)
        assert auto_root.parent is None
        assert auto_root.attributes.get("neatlogs.auto_root") is True
        assert auto_root.attributes.get(SESSION_ID_KEY) == "iso_tool_s"
        assert auto_root.attributes.get(SESSION_NAME_KEY) == "Isolated Tool Title"
        assert auto_root.attributes.get(SESSION_PARENT_ID_KEY) == "iso_tool_parent"
        assert SESSION_ID_KEY not in tool_child.attributes
        assert SESSION_NAME_KEY not in tool_child.attributes
        assert SESSION_PARENT_ID_KEY not in tool_child.attributes

        # Host span stayed completely untouched.
        host_spans = host_exporter.get_finished_spans()
        assert len(host_spans) == 1
        assert SESSION_ID_KEY not in host_spans[0].attributes
        assert SESSION_NAME_KEY not in host_spans[0].attributes
        assert SESSION_PARENT_ID_KEY not in host_spans[0].attributes
    finally:
        set_neatlogs_provider(None)
        private_provider.shutdown()
        host_provider.shutdown()


@pytest.mark.parametrize("isolated", [False, True])
def test_percall_session_id_override_and_empty_clear_with_processor(monkeypatch, isolated):
    """With NeatlogsSpanProcessor attached, per-call session_id='other' inside
    identify(session_id='parent', session_name='Parent Title', parent_session_id='grand')
    must NOT inherit outer session_name or parent_session_id (including auto-root
    WORKFLOW spans), and explicit session_name='' / parent_session_id='' must clear
    values pre-stamped during on_start()."""
    monkeypatch.setenv("NEATLOGS_AUTO_ROOT", "true")
    host_provider = None
    if isolated:
        host_provider, _, provider, exporter = _install_isolated_with_processor()
    else:
        provider, exporter = _provider_with_neatlogs_processor()
        _install(provider)

    try:

        @neatlogs_span(kind="WORKFLOW", session_id="other")
        def override_workflow():
            return 1

        @neatlogs_span(kind="TOOL", name="override_tool_span", session_id="other")
        def override_tool():
            return 2

        @neatlogs_span(kind="WORKFLOW", session_name="")
        def clear_name_workflow():
            return 3

        @neatlogs_span(kind="MCP_TOOL", tool_name="override_mcp", session_id="other")
        def override_mcp():
            return {"ok": True}

        with identify(
            session_id="parent",
            session_name="Parent Title",
            parent_session_id="grand",
        ):
            # 1. trace() switching session_id -> clears pre-stamped name & parent
            with nl_trace("trace_other", session_id="other"):
                pass

            # 2. trace() switching session_id WITH explicit session_name -> keeps new name, clears parent
            with nl_trace("trace_other_named", session_id="other", session_name="Other Title"):
                pass

            # 3. trace(kind="TOOL") auto-root switching session_id -> clears pre-stamped name & parent on auto-root
            with nl_trace("trace_other_tool", kind="TOOL", session_id="other"):
                pass

            # 4. @span(WORKFLOW), @span(TOOL) auto-root, @span(MCP_TOOL) switching session_id
            assert override_workflow() == 1
            assert override_tool() == 2
            assert override_mcp() == {"ok": True}

            # 5. Same session, explicit empty / control-only session_name clears pre-stamped title
            with nl_trace("trace_clear_empty_name", session_name=""):
                pass
            with nl_trace("trace_clear_ctrl_name", session_name="\x00\u202e   "):
                pass
            assert clear_name_workflow() == 3

            # 6. Same session, explicit empty parent_session_id clears pre-stamped parent
            with nl_trace("trace_clear_empty_parent", parent_session_id=""):
                pass

            # 7. Explicit same session_id='parent' STILL inherits session_name & parent_session_id
            with nl_trace("trace_same_session", session_id="parent"):
                pass

        spans = exporter.get_finished_spans()
        by_name = {s.name: s for s in spans}

        for name in ("trace_other", "override_workflow", "override_mcp.tool"):
            s = by_name[name]
            assert s.parent is None
            assert s.attributes.get(SESSION_ID_KEY) == "other"
            assert SESSION_NAME_KEY not in s.attributes
            assert SESSION_PARENT_ID_KEY not in s.attributes

        named = by_name["trace_other_named"]
        assert named.attributes.get(SESSION_ID_KEY) == "other"
        assert named.attributes.get(SESSION_NAME_KEY) == "Other Title"
        assert SESSION_PARENT_ID_KEY not in named.attributes

        # Auto-root spans for trace(kind="TOOL") and @span(kind="TOOL")
        for tool_name in ("trace_other_tool", "override_tool_span"):
            child = by_name[tool_name]
            assert child.parent is not None
            assert SESSION_ID_KEY not in child.attributes
            assert SESSION_NAME_KEY not in child.attributes
            assert SESSION_PARENT_ID_KEY not in child.attributes
            auto_root = next(s for s in spans if s.context.span_id == child.parent.span_id)
            assert auto_root.parent is None
            assert auto_root.attributes.get("neatlogs.auto_root") is True
            assert auto_root.attributes.get(SESSION_ID_KEY) == "other"
            assert SESSION_NAME_KEY not in auto_root.attributes
            assert SESSION_PARENT_ID_KEY not in auto_root.attributes

        for name in ("trace_clear_empty_name", "trace_clear_ctrl_name", "clear_name_workflow"):
            s = by_name[name]
            assert s.attributes.get(SESSION_ID_KEY) == "parent"
            assert SESSION_NAME_KEY not in s.attributes
            assert s.attributes.get(SESSION_PARENT_ID_KEY) == "grand"

        cleared_parent = by_name["trace_clear_empty_parent"]
        assert cleared_parent.attributes.get(SESSION_ID_KEY) == "parent"
        assert cleared_parent.attributes.get(SESSION_NAME_KEY) == "Parent Title"
        assert SESSION_PARENT_ID_KEY not in cleared_parent.attributes

        same = by_name["trace_same_session"]
        assert same.attributes.get(SESSION_ID_KEY) == "parent"
        assert same.attributes.get(SESSION_NAME_KEY) == "Parent Title"
        assert same.attributes.get(SESSION_PARENT_ID_KEY) == "grand"
    finally:
        set_neatlogs_provider(None)
        provider.shutdown()
        if host_provider is not None:
            host_provider.shutdown()


def test_delete_pre_stamped_session_attrs_fail_open_on_dict_and_ended_spans(
    tracer_provider, in_memory_span_exporter
):
    """Fail-open deletion works on custom dict-backed spans and never raises on
    ended / immutable OTel spans."""
    _install(tracer_provider)

    class DictBackedSpan:
        def __init__(self):
            self.attributes = {
                SESSION_ID_KEY: "parent",
                SESSION_NAME_KEY: "Pre-stamped Title",
                SESSION_PARENT_ID_KEY: "grand",
            }

        def set_attribute(self, key, value):
            self.attributes[key] = value

    fake_span = DictBackedSpan()
    with identify(session_id="parent", session_name="Pre-stamped Title", parent_session_id="grand"):
        apply_session_attributes(fake_span, session_id="other", is_root=True)
    assert fake_span.attributes == {SESSION_ID_KEY: "other"}

    # Ended OTel span has immutable BoundedAttributes — must not raise.
    tracer = trace.get_tracer(__name__)
    with identify(session_id="parent", session_name="Parent Title", parent_session_id="grand"):
        ended_span = tracer.start_span("already_ended")
        ended_span.set_attribute(SESSION_NAME_KEY, "Parent Title")
        ended_span.end()
        apply_session_attributes(ended_span, session_id="other", is_root=True)
        apply_session_attributes(ended_span, session_name="", parent_session_id="", is_root=True)


def test_sanitize_session_name_padding_zero_width_surrogates_and_linear_time():
    """Verify >4096 leading padding, zero-width / surrogate stripping, oversized
    JWT truncation, trailing partial-token drop, and <50 ms linear-time bounds on
    1 MiB payloads and 100,000 unclosed PEM headers."""
    synth_sk = "sk-" + "proj-1234567890abcdef1234"

    # > 4096 leading spaces / NULs / controls before a secret must still redact it.
    assert sanitize_session_name(" " * 5000 + synth_sk) == "[REDACTED]"
    assert sanitize_session_name("\x00" * 5000 + synth_sk) == "[REDACTED]"
    assert sanitize_session_name(" \t\r\n\x00\u200b\u202e" * 1000 + synth_sk) == "[REDACTED]"
    # Straddling the 65,536 raw-scan ceiling via mid-token continuation.
    assert sanitize_session_name(" " * 65_530 + synth_sk) == "[REDACTED]"
    # Past raw scan ceiling with only padding -> None (zero leak).
    assert sanitize_session_name(" " * 70_000 + synth_sk) is None

    # Truncated trailing partial token when token_start > 0 is dropped cleanly.
    truncated_tail = "Prefix " + "x" * 1010 + " " + "sk-" + "proj-" + "a" * 600
    cleaned_tail = sanitize_session_name(truncated_tail)
    assert cleaned_tail is not None
    assert "sk-" not in cleaned_tail

    # Oversized 2-segment / truncated JWT as a single token (token_start == 0) still redacts.
    oversized_jwt = "eyJ" + "a" * 500 + ".eyJ" + "b" * 500 + "." + "c" * 1000
    assert sanitize_session_name(oversized_jwt) == "[REDACTED]"

    # Lone UTF-16 surrogates are stripped cleanly so output is valid UTF-8.
    surrogate_title = sanitize_session_name("Hello \ud800world\udfff")
    assert surrogate_title == "Hello world"
    surrogate_title.encode("utf-8")
    assert sanitize_session_name("\ud800\udc00\udfff") is None

    # Unicode whitespace (NBSP, NEL, line separator, ideographic space) collapses to ASCII space.
    assert sanitize_session_name("Hello\u00a0\x85\u2028\u3000World") == "Hello World"

    # Linear-time execution (< 50 ms each) on 1 MiB inputs and 100,000 unclosed PEM headers.
    pem_flood = ("-----BEGIN " + "PRIVATE KEY----- ") * 100_000
    adversarial_cases = [
        ("1MiB spaces", " " * (1024 * 1024), None),
        ("1MiB NULs", "\x00" * (1024 * 1024), None),
        ("1MiB printable", "A" * (1024 * 1024), "A" * 255),
        ("100k unclosed PEM", pem_flood, "[REDACTED]"),
    ]
    for label, payload, expected in adversarial_cases:
        t0 = time.perf_counter()
        result = sanitize_session_name(payload)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        assert result == expected, f"unexpected output for {label}"
        assert elapsed_ms < 50.0, f"{label} took {elapsed_ms:.2f} ms (expected < 50 ms)"

    # Even without the pre-collapse scan cap, _redact_pem_private_keys is O(N).
    t0 = time.perf_counter()
    assert _redact_pem_private_keys(pem_flood) == "[REDACTED]"
    direct_pem_ms = (time.perf_counter() - t0) * 1000
    assert direct_pem_ms < 50.0, f"direct PEM scan took {direct_pem_ms:.2f} ms (expected < 50 ms)"


def test_ended_parent_non_isolated_never_stamps_root_only_session_attrs():
    """In non-isolated mode, delayed spans running under an ended parent or a
    NonRecordingSpan parent have a non-None span.parent and must NEVER receive
    root-only session attributes."""
    provider, exporter = _provider_with_neatlogs_processor()
    _install(provider)
    try:
        tracer = trace.get_tracer(__name__)

        @neatlogs_span(
            kind="WORKFLOW",
            name="late_under_otel_parent",
            session_id="late_s1",
            session_name="Late Title 1",
            parent_session_id="late_p1",
        )
        def late_under_otel_parent():
            return "ok"

        @neatlogs_span(
            kind="WORKFLOW",
            name="late_under_nl_parent",
            session_id="late_s2",
            session_name="Late Title 2",
            parent_session_id="late_p2",
        )
        def late_under_nl_parent():
            return "ok"

        @neatlogs_span(
            kind="WORKFLOW",
            name="under_non_recording",
            session_id="late_s3",
            session_name="Late Title 3",
            parent_session_id="late_p3",
        )
        def under_non_recording():
            return "ok"

        # 1. Ended OTel span captured in copied context (no _NEATLOGS_ACTIVE_KEY).
        with tracer.start_as_current_span("ended_otel_parent") as p1:
            otel_copied = contextvars.copy_context()
            p1_span_id = p1.context.span_id
        assert not p1.is_recording()
        otel_copied.run(late_under_otel_parent)

        # 2. Ended Neatlogs trace() span captured in copied context.
        with nl_trace("ended_nl_parent", session_id="orig_s", session_name="Orig Title") as p2:
            nl_copied = contextvars.copy_context()
            p2_span_id = p2.context.span_id
        assert not p2.is_recording()

        def _run_delayed_nl():
            with nl_trace(
                "late_trace_under_nl_parent",
                session_id="late_t_s",
                session_name="Late Trace Title",
                parent_session_id="late_t_p",
            ):
                pass
            late_under_nl_parent()

        nl_copied.run(_run_delayed_nl)

        # 3. NonRecordingSpan parent with a valid SpanContext.
        non_rec_ctx = trace.SpanContext(
            trace_id=0x11111111111111111111111111111111,
            span_id=0x2222222222222222,
            is_remote=False,
            trace_flags=trace.TraceFlags(trace.TraceFlags.SAMPLED),
        )
        with trace.use_span(trace.NonRecordingSpan(non_rec_ctx)):
            under_non_recording()

        # 4. Direct apply_session_attributes(..., is_root=True) on a child span is blocked.
        with tracer.start_as_current_span("direct_root"):
            with tracer.start_as_current_span("direct_child") as child_span:
                apply_session_attributes(
                    child_span,
                    session_id="forced_s",
                    is_root=True,
                    session_name="Forced Title",
                    parent_session_id="forced_p",
                )

        by_name = {s.name: s for s in exporter.get_finished_spans()}
        assert by_name["late_under_otel_parent"].parent.span_id == p1_span_id
        assert by_name["late_trace_under_nl_parent"].parent.span_id == p2_span_id
        assert by_name["late_under_nl_parent"].parent.span_id == p2_span_id
        assert by_name["under_non_recording"].parent.span_id == non_rec_ctx.span_id
        assert by_name["direct_child"].parent is not None

        for child_name in (
            "late_under_otel_parent",
            "late_trace_under_nl_parent",
            "late_under_nl_parent",
            "under_non_recording",
            "direct_child",
        ):
            attrs = by_name[child_name].attributes
            assert SESSION_ID_KEY not in attrs, f"{child_name} unexpectedly stamped session.id"
            assert SESSION_NAME_KEY not in attrs, f"{child_name} unexpectedly stamped session.name"
            assert (
                SESSION_PARENT_ID_KEY not in attrs
            ), f"{child_name} unexpectedly stamped session.parent_id"
    finally:
        set_neatlogs_provider(None)
        provider.shutdown()


def test_ended_parent_isolated_copied_context_starts_fresh_root_and_auto_root(monkeypatch):
    """In isolated mode, a copied context whose Neatlogs parent span has already
    ended must report _has_active_recording_parent() == False (agreeing with
    _neatlogs_root_kwargs()), starting a clean root / auto-root rather than
    inheriting a stale active flag or leaking into a foreign host span."""
    monkeypatch.setenv("NEATLOGS_AUTO_ROOT", "true")
    host_provider, host_exporter, private_provider, private_exporter = (
        _install_isolated_with_processor()
    )
    try:
        host_tracer = host_provider.get_tracer("foreign.host")

        with nl_trace("iso_parent", session_id="s_orig", session_name="Original") as parent_span:
            copied = contextvars.copy_context()
            parent_trace_id = parent_span.context.trace_id
        assert not parent_span.is_recording()

        @neatlogs_span(
            kind="TOOL",
            name="iso_delayed_tool",
            session_id="s_tool_delayed",
            session_name="Delayed Tool Root",
            parent_session_id="p_tool_delayed",
        )
        def delayed_tool():
            return "tool_ok"

        def _run_after_parent_ended():
            # Even with an active foreign host span on the global context,
            # Neatlogs agrees there is no active Neatlogs parent.
            with host_tracer.start_as_current_span("foreign_during_delayed"):
                assert _has_active_recording_parent() is False
                root_ctx = _neatlogs_root_kwargs().get("context")
                assert root_ctx is not None
                assert not trace.get_current_span(root_ctx).get_span_context().is_valid

                with nl_trace(
                    "iso_delayed_trace",
                    session_id="s_delayed",
                    session_name="Delayed Trace Root",
                    parent_session_id="p_delayed",
                ):
                    pass

                assert delayed_tool() == "tool_ok"

        copied.run(_run_after_parent_ended)

        spans = private_exporter.get_finished_spans()
        by_name = {s.name: s for s in spans}

        delayed_trace = by_name["iso_delayed_trace"]
        assert delayed_trace.parent is None
        assert delayed_trace.context.trace_id != parent_trace_id
        assert delayed_trace.attributes.get(SESSION_ID_KEY) == "s_delayed"
        assert delayed_trace.attributes.get(SESSION_NAME_KEY) == "Delayed Trace Root"
        assert delayed_trace.attributes.get(SESSION_PARENT_ID_KEY) == "p_delayed"

        tool_span = by_name["iso_delayed_tool"]
        assert tool_span.parent is not None
        assert tool_span.context.trace_id != parent_trace_id
        assert SESSION_ID_KEY not in tool_span.attributes
        assert SESSION_NAME_KEY not in tool_span.attributes
        assert SESSION_PARENT_ID_KEY not in tool_span.attributes

        auto_root = next(s for s in spans if s.context.span_id == tool_span.parent.span_id)
        assert auto_root.parent is None
        assert auto_root.attributes.get("neatlogs.auto_root") is True
        assert auto_root.attributes.get(SESSION_ID_KEY) == "s_tool_delayed"
        assert auto_root.attributes.get(SESSION_NAME_KEY) == "Delayed Tool Root"
        assert auto_root.attributes.get(SESSION_PARENT_ID_KEY) == "p_tool_delayed"

        # Foreign host span stayed untouched and separate.
        host_spans = host_exporter.get_finished_spans()
        assert len(host_spans) == 1
        assert host_spans[0].context.trace_id != delayed_trace.context.trace_id
        assert host_spans[0].context.trace_id != auto_root.context.trace_id
        assert SESSION_ID_KEY not in host_spans[0].attributes
    finally:
        set_neatlogs_provider(None)
        private_provider.shutdown()
        host_provider.shutdown()


def test_trace_preserves_empty_explicit_context_over_global_current(monkeypatch):
    """Regression test for context.py: an empty Context() returned by
    _neatlogs_root_kwargs() is falsy as a dict and must NOT fall back via `or`
    to otel_context.get_current()."""
    from opentelemetry.context import Context

    host_provider, _, private_provider, private_exporter = _install_isolated_with_processor()
    try:
        host_tracer = host_provider.get_tracer("foreign.host")
        monkeypatch.setattr("neatlogs._wrap_utils._has_active_recording_parent", lambda: True)
        monkeypatch.setattr(
            "neatlogs._wrap_utils._neatlogs_root_kwargs", lambda: {"context": Context()}
        )

        with host_tracer.start_as_current_span("foreign_parent") as foreign_span:
            with nl_trace("detached_span"):
                pass

        finished = next(
            s for s in private_exporter.get_finished_spans() if s.name == "detached_span"
        )
        assert finished.parent is None
        assert finished.context.trace_id != foreign_span.context.trace_id
    finally:
        set_neatlogs_provider(None)
        private_provider.shutdown()
        host_provider.shutdown()


# ---------------------------------------------------------------------------
# Round 3 review fixes: export-boundary session sanitization (F-1),
# nested identify parent_session_id reset & self-parent guards (F-2/F-4),
# and single-token oversized JOSE header JWT prefix redaction (F-3)
# ---------------------------------------------------------------------------


def test_sanitize_session_snapshot_fast_path_and_invariants():
    """sanitize_session_snapshot fast-paths in O(1), preserves child session.id,
    enforces root-only session.name/parent_id, and never raises on faulty inputs."""

    class BrokenStr:
        def __str__(self):
            raise RuntimeError("boom")

    # Non-MutableMapping attributes fast-path to False without raising.
    assert sanitize_session_snapshot({"attributes": None}, is_root=True) is False
    assert sanitize_session_snapshot({"attributes": "not-a-mapping"}, is_root=True) is False
    assert (
        sanitize_session_snapshot(
            {"attributes": MappingProxyType({SESSION_NAME_KEY: "x"})}, is_root=True
        )
        is False
    )

    # Absent name & parent fast-path to False and preserve framework session.id on child spans.
    child_fw = {"attributes": {SESSION_ID_KEY: "fw_session_1"}}
    assert sanitize_session_snapshot(child_fw, is_root=False) is False
    assert child_fw["attributes"] == {SESSION_ID_KEY: "fw_session_1"}

    # Child span strips session.name & session.parent_id while keeping session.id intact.
    child_dirty = {
        "attributes": {
            SESSION_ID_KEY: "fw_session_2",
            SESSION_NAME_KEY: "Child Title",
            SESSION_PARENT_ID_KEY: "parent_2",
        }
    }
    assert sanitize_session_snapshot(child_dirty, is_root=False) is True
    assert child_dirty["attributes"] == {SESSION_ID_KEY: "fw_session_2"}

    # Clean root snapshot returns False without mutating.
    clean_root = {
        "attributes": {
            SESSION_ID_KEY: "s_1",
            SESSION_NAME_KEY: "Clean Title",
            SESSION_PARENT_ID_KEY: "p_1",
        }
    }
    assert sanitize_session_snapshot(clean_root, is_root=True) is False
    assert clean_root["attributes"] == {
        SESSION_ID_KEY: "s_1",
        SESSION_NAME_KEY: "Clean Title",
        SESSION_PARENT_ID_KEY: "p_1",
    }

    # Root sanitization: >255 truncation, secret/bidi/surrogate scrubbing, non-str coercion,
    # self-parenting removal, whitespace trimming, and empty/broken removal.
    dirty_root = {
        "attributes": {
            SESSION_ID_KEY: "s_1",
            SESSION_NAME_KEY: "Title \u202e sk-proj-1234567890abcdef1234 \ud800 " + "a" * 300,
            SESSION_PARENT_ID_KEY: "  s_1  ",
        }
    }
    assert sanitize_session_snapshot(dirty_root, is_root=True) is True
    cleaned_name = dirty_root["attributes"][SESSION_NAME_KEY]
    assert len(cleaned_name) == 255
    assert "sk-proj-" not in cleaned_name
    assert "\u202e" not in cleaned_name
    cleaned_name.encode("utf-8")
    assert SESSION_PARENT_ID_KEY not in dirty_root["attributes"]

    empty_and_broken = {
        "attributes": {
            SESSION_NAME_KEY: "   \x00\u202e  ",
            SESSION_PARENT_ID_KEY: BrokenStr(),
        }
    }
    assert sanitize_session_snapshot(empty_and_broken, is_root=True) is True
    assert empty_and_broken["attributes"] == {}

    coerced_root = {
        "attributes": {
            SESSION_ID_KEY: "s_coerced",
            SESSION_NAME_KEY: 12345,
            SESSION_PARENT_ID_KEY: "  p_trimmed  ",
        }
    }
    assert sanitize_session_snapshot(coerced_root, is_root=True) is True
    assert coerced_root["attributes"][SESSION_NAME_KEY] == "12345"
    assert coerced_root["attributes"][SESSION_PARENT_ID_KEY] == "p_trimmed"

    surrogate_parent = {
        "attributes": {
            SESSION_ID_KEY: "s_surr",
            SESSION_PARENT_ID_KEY: "p_\ud8001",
        }
    }
    assert sanitize_session_snapshot(surrogate_parent, is_root=True) is True
    assert surrogate_parent["attributes"][SESSION_PARENT_ID_KEY] == "p_1"
    surrogate_parent["attributes"][SESSION_PARENT_ID_KEY].encode("utf-8")


def test_masking_and_byte_limited_exporter_enforces_session_invariants_pre_and_post_mask():
    """Pre-mask and post-mask export boundary enforces session.name / session.parent_id
    invariants and prevents lone UTF-16 surrogates from crashing ByteLimitedSpanExporter
    and dropping sibling spans in the same batch."""
    # 1. Pre-mask (mask=None): both error sanitization and session sanitization run
    # without short-circuiting, child session.id is preserved, and sibling spans survive.
    raw_collector = InMemorySpanExporter()
    raw_provider = TracerProvider()
    raw_provider.add_span_processor(SimpleSpanProcessor(raw_collector))
    raw_tracer = raw_provider.get_tracer(__name__)

    with raw_tracer.start_as_current_span("pre_root_dirty") as r1:
        r1.set_attribute("exception.message", "api_key=super_secret_value_12345")
        r1.set_attribute(SESSION_ID_KEY, "s_pre")
        r1.set_attribute(
            SESSION_NAME_KEY,
            "Root \ud800 sk-proj-1234567890abcdef1234 " + "x" * 300,
        )
        r1.set_attribute(SESSION_PARENT_ID_KEY, "s_pre")
        with raw_tracer.start_as_current_span("pre_child_fw") as c1:
            c1.set_attribute(SESSION_ID_KEY, "fw_child_session")
            c1.set_attribute(SESSION_NAME_KEY, "Must Strip Child Name")
            c1.set_attribute(SESSION_PARENT_ID_KEY, "Must Strip Child Parent")
    with raw_tracer.start_as_current_span("pre_sibling_clean") as s1:
        s1.set_attribute("custom.ok", "yes")

    pre_spans = list(raw_collector.get_finished_spans())
    raw_provider.shutdown()

    pre_sink = InMemorySpanExporter()
    pre_exporter = MaskingSpanExporter(ByteLimitedSpanExporter(pre_sink), mask=None)
    try:
        assert pre_exporter.export(pre_spans) is SpanExportResult.SUCCESS
    finally:
        pre_exporter.shutdown()

    pre_by_name = {s.name: s for s in pre_sink.get_finished_spans()}
    assert set(pre_by_name) == {"pre_root_dirty", "pre_child_fw", "pre_sibling_clean"}

    pre_root = pre_by_name["pre_root_dirty"]
    assert "super_secret_value_12345" not in pre_root.attributes["exception.message"]
    assert "[REDACTED]" in pre_root.attributes["exception.message"]
    assert "neatlogs.capture_fidelity" not in pre_root.attributes
    assert len(pre_root.attributes[SESSION_NAME_KEY]) == 255
    assert "sk-proj-" not in pre_root.attributes[SESSION_NAME_KEY]
    pre_root.attributes[SESSION_NAME_KEY].encode("utf-8")
    assert SESSION_PARENT_ID_KEY not in pre_root.attributes

    pre_child = pre_by_name["pre_child_fw"]
    assert pre_child.attributes.get(SESSION_ID_KEY) == "fw_child_session"
    assert SESSION_NAME_KEY not in pre_child.attributes
    assert SESSION_PARENT_ID_KEY not in pre_child.attributes

    assert pre_by_name["pre_sibling_clean"].attributes.get("custom.ok") == "yes"

    # 2. Post-mask: user mask expands >255, empties name, injects secret/bidi/surrogate,
    # sets self-parent, injects child session name/parent while keeping child session.id,
    # and returns a read-only MappingProxyType — all scrubbed before ByteLimitedSpanExporter.
    post_collector = InMemorySpanExporter()
    post_provider = TracerProvider()
    post_provider.add_span_processor(SimpleSpanProcessor(post_collector))
    post_tracer = post_provider.get_tracer(__name__)

    with post_tracer.start_as_current_span("post_expand"):
        pass
    with post_tracer.start_as_current_span("post_empty"):
        pass
    with post_tracer.start_as_current_span("post_surrogate_secret"):
        pass
    with post_tracer.start_as_current_span("post_self_parent") as sp:
        sp.set_attribute(SESSION_ID_KEY, "s_self")
    with post_tracer.start_as_current_span("post_readonly_attrs"):
        pass
    with post_tracer.start_as_current_span("post_parent_for_child") as p_root:
        p_root.set_attribute(SESSION_ID_KEY, "s_outer")
        with post_tracer.start_as_current_span("post_child_injected"):
            pass
    with post_tracer.start_as_current_span("post_sibling_ok") as sib:
        sib.set_attribute("sibling.preserved", True)

    post_spans = list(post_collector.get_finished_spans())
    post_provider.shutdown()

    def hostile_mask(snapshot):
        name = snapshot["name"]
        attrs = snapshot["attributes"]
        if name == "post_expand":
            attrs[SESSION_NAME_KEY] = "Expanded " + "z" * 300
        elif name == "post_empty":
            attrs[SESSION_NAME_KEY] = "   \t\n  "
        elif name == "post_surrogate_secret":
            attrs[SESSION_NAME_KEY] = "Leak \u202e sk-proj-1234567890abcdef1234 \ud800 end"
            attrs[SESSION_PARENT_ID_KEY] = "  valid_parent  "
        elif name == "post_self_parent":
            attrs[SESSION_PARENT_ID_KEY] = "s_self"
        elif name == "post_readonly_attrs":
            snapshot["attributes"] = MappingProxyType(
                {SESSION_NAME_KEY: "Readonly \ud800 " + "q" * 300}
            )
        elif name == "post_child_injected":
            attrs[SESSION_ID_KEY] = "fw_child_kept"
            attrs[SESSION_NAME_KEY] = "Injected child title"
            attrs[SESSION_PARENT_ID_KEY] = "Injected child parent"
        return snapshot

    post_sink = InMemorySpanExporter()
    post_exporter = MaskingSpanExporter(ByteLimitedSpanExporter(post_sink), mask=hostile_mask)
    try:
        assert post_exporter.export(post_spans) is SpanExportResult.SUCCESS
    finally:
        post_exporter.shutdown()

    post_by_name = {s.name: s for s in post_sink.get_finished_spans()}
    assert set(post_by_name) == {
        "post_expand",
        "post_empty",
        "post_surrogate_secret",
        "post_self_parent",
        "post_readonly_attrs",
        "post_parent_for_child",
        "post_child_injected",
        "post_sibling_ok",
    }

    assert len(post_by_name["post_expand"].attributes[SESSION_NAME_KEY]) == 255
    assert SESSION_NAME_KEY not in post_by_name["post_empty"].attributes

    surr_attrs = post_by_name["post_surrogate_secret"].attributes
    assert surr_attrs[SESSION_NAME_KEY] == "Leak [REDACTED] end"
    surr_attrs[SESSION_NAME_KEY].encode("utf-8")
    assert surr_attrs[SESSION_PARENT_ID_KEY] == "valid_parent"

    assert SESSION_PARENT_ID_KEY not in post_by_name["post_self_parent"].attributes

    ro_name = post_by_name["post_readonly_attrs"].attributes[SESSION_NAME_KEY]
    assert len(ro_name) == 255
    ro_name.encode("utf-8")

    child_attrs = post_by_name["post_child_injected"].attributes
    assert child_attrs.get(SESSION_ID_KEY) == "fw_child_kept"
    assert SESSION_NAME_KEY not in child_attrs
    assert SESSION_PARENT_ID_KEY not in child_attrs

    assert post_by_name["post_sibling_ok"].attributes.get("sibling.preserved") is True


def test_nested_identify_parent_reset_self_parent_guard_and_accessor_normalization():
    """Nested identify(session_id=...) resets outer parent_session_id, returning to outer
    session_id avoids self-parenting, per-call apply_session_attributes suppresses
    self-parenting, and empty/whitespace identify values normalize to None."""
    provider, exporter = _provider_with_neatlogs_processor()
    _install(provider)
    try:
        # 1. Nested session_id switch resets parent_session_id (grandchild + return to root).
        with identify(session_id="s_root", session_name="Root Title"):
            assert current_session_id() == "s_root"
            assert current_session_name() == "Root Title"
            assert current_parent_session_id() is None

            with identify(session_id="s_child", parent_session_id="s_root"):
                assert current_session_id() == "s_child"
                assert current_session_name() is None
                assert current_parent_session_id() == "s_root"

                # Omitting session_id or repeating the same session_id preserves parent_session_id.
                with identify(end_user_id="u_same"):
                    assert current_parent_session_id() == "s_root"
                with identify(session_id="s_child", end_user_id="u_same_2"):
                    assert current_parent_session_id() == "s_root"

                # Switching to grandchild without parent_session_id MUST NOT leak s_root.
                with identify(session_id="s_grandchild"):
                    assert current_session_id() == "s_grandchild"
                    assert current_session_name() is None
                    assert current_parent_session_id() is None
                    with nl_trace("grandchild_turn"):
                        pass

                assert current_session_id() == "s_child"
                assert current_parent_session_id() == "s_root"

                # Returning to outer s_root MUST NOT create self-parenting s_root -> s_root.
                with identify(session_id="s_root"):
                    assert current_session_id() == "s_root"
                    assert current_session_name() is None
                    assert current_parent_session_id() is None
                    with nl_trace("return_root_turn"):
                        pass

                assert current_session_id() == "s_child"
                assert current_parent_session_id() == "s_root"

            assert current_session_id() == "s_root"
            assert current_session_name() == "Root Title"
            assert current_parent_session_id() is None

        # 2. Explicit self-parenting in identify() yields None (same-block and inherited session_id).
        with identify(session_id="s_cycle", parent_session_id="s_cycle"):
            assert current_session_id() == "s_cycle"
            assert current_parent_session_id() is None
            with nl_trace("identify_self_parent_turn"):
                pass

        with identify(session_id="s_cycle", parent_session_id="  s_cycle  "):
            assert current_parent_session_id() is None

        with identify(session_id="s_cycle", parent_session_id="s_real_parent"):
            assert current_parent_session_id() == "s_real_parent"
            with identify(parent_session_id="s_cycle"):
                assert current_session_id() == "s_cycle"
                assert current_parent_session_id() is None
            assert current_parent_session_id() == "s_real_parent"

        # 3. F-4 accessor normalization parity for empty / whitespace / control-only / trimmed inputs.
        with identify(session_id="s_norm", session_name="", parent_session_id="   "):
            assert current_session_name() is None
            assert current_parent_session_id() is None

        with identify(session_id="s_norm", session_name="   \x00\u202e  ", parent_session_id=""):
            assert current_session_name() is None
            assert current_parent_session_id() is None

        with identify(
            session_id="s_norm",
            session_name="  Clean\tTitle  ",
            parent_session_id="  p_trimmed  ",
        ):
            assert current_session_name() == "Clean Title"
            assert current_parent_session_id() == "p_trimmed"
            with identify(session_name="", parent_session_id="   "):
                assert current_session_name() is None
                assert current_parent_session_id() is None
            assert current_session_name() == "Clean Title"
            assert current_parent_session_id() == "p_trimmed"

        # 4. Per-call apply_session_attributes self-parenting suppression (including clearing
        # pre-stamped parent_session_id from NeatlogsSpanProcessor.on_start).
        with identify(session_id="s_outer", parent_session_id="s_grand"):
            with nl_trace(
                "percall_self_parent_override",
                session_id="s_outer",
                parent_session_id="s_outer",
            ):
                pass
            with nl_trace(
                "percall_self_parent_new",
                session_id="s_new",
                parent_session_id="  s_new  ",
            ):
                pass

        class DictSpan:
            def __init__(self):
                self.attributes = {
                    SESSION_ID_KEY: "s_direct",
                    SESSION_PARENT_ID_KEY: "old_parent",
                }

            def set_attribute(self, key, value):
                self.attributes[key] = value

        direct_span = DictSpan()
        apply_session_attributes(
            direct_span,
            session_id="s_direct",
            is_root=True,
            parent_session_id="s_direct",
        )
        assert direct_span.attributes == {SESSION_ID_KEY: "s_direct"}

        by_name = {s.name: s for s in exporter.get_finished_spans()}
        assert by_name["grandchild_turn"].attributes.get(SESSION_ID_KEY) == "s_grandchild"
        assert SESSION_PARENT_ID_KEY not in by_name["grandchild_turn"].attributes

        assert by_name["return_root_turn"].attributes.get(SESSION_ID_KEY) == "s_root"
        assert SESSION_PARENT_ID_KEY not in by_name["return_root_turn"].attributes

        assert by_name["identify_self_parent_turn"].attributes.get(SESSION_ID_KEY) == "s_cycle"
        assert SESSION_PARENT_ID_KEY not in by_name["identify_self_parent_turn"].attributes

        assert by_name["percall_self_parent_override"].attributes.get(SESSION_ID_KEY) == "s_outer"
        assert SESSION_PARENT_ID_KEY not in by_name["percall_self_parent_override"].attributes

        assert by_name["percall_self_parent_new"].attributes.get(SESSION_ID_KEY) == "s_new"
        assert SESSION_PARENT_ID_KEY not in by_name["percall_self_parent_new"].attributes
    finally:
        set_neatlogs_provider(None)
        provider.shutdown()


def test_sanitize_session_name_single_token_oversized_jose_header_jwt():
    """Single-token JWT at index 0 with >1,600-char base64url JOSE header segment
    redacts to '[REDACTED]' without false-positiving ordinary prose or short words."""
    oversized_header_jwt = "eyJ" + "a" * 1650 + ".eyJ" + "b" * 100 + ".sig1234567890"
    assert sanitize_session_name(oversized_header_jwt) == "[REDACTED]"

    # Uncompleted single-token JOSE header without a dot before the 1,536-char cap.
    assert sanitize_session_name("eyJ" + "a" * 1700) == "[REDACTED]"

    # Leading whitespace/controls/zero-width chars before/inside the oversized header.
    assert (
        sanitize_session_name("   \x00\u202e" + "eyJ" + "\u200b" + "a" * 1650 + ".eyJ" + "b" * 40)
        == "[REDACTED]"
    )

    # First dot straddling the 1,536-char continuation cap.
    assert (
        sanitize_session_name("eyJ" + "a" * 1530 + ".eyJ" + "b" * 100 + ".sig1234567890")
        == "[REDACTED]"
    )

    # Oversized non-eyJ second segment (e.g. JWE) cut off before the closing dot.
    assert (
        sanitize_session_name("eyJ" + "a" * 20 + "." + "b" * 1650 + ".sig1234567890")
        == "[REDACTED]"
    )

    # Single token with key= prefix before the oversized JOSE header.
    assert (
        sanitize_session_name("token=eyJ" + "a" * 1650 + ".eyJ" + "b" * 40 + ".sig1234567890")
        == "token=[REDACTED]"
    )

    # Ordinary prose, short words starting with eyJ, and non-secret huge strings stay intact.
    assert sanitize_session_name("eyJ") == "eyJ"
    assert sanitize_session_name("eyJshort") == "eyJshort"
    assert sanitize_session_name("eyJ is a base64 JSON prefix") == "eyJ is a base64 JSON prefix"
    assert sanitize_session_name("eyJ_demo_session_title") == "eyJ_demo_session_title"
    assert sanitize_session_name("eyJabc " + "x" * 2000) == "eyJabc"
    assert sanitize_session_name("A" * 200_000) == "A" * 255

    # Linear-time bound (< 50 ms) on a 1 MiB oversized JOSE header JWT.
    huge_jwt = "eyJ" + "a" * (1024 * 1024) + ".eyJ" + "b" * 100 + ".sig1234567890"
    t0 = time.perf_counter()
    assert sanitize_session_name(huge_jwt) == "[REDACTED]"
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert elapsed_ms < 50.0, f"1 MiB oversized JWT took {elapsed_ms:.2f} ms (expected < 50 ms)"
