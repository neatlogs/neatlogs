"""A Ctrl-C inside Hermes must still end the span and detach its context."""

import sys
import types

import pytest
from opentelemetry.trace import StatusCode

import neatlogs.hermes as hermes


class FakeSpan:
    def __init__(self):
        self.attrs = {}
        self.status = None
        self.exceptions = []
        self.ended = False

    def set_attribute(self, key, value):
        self.attrs[key] = value

    def set_status(self, status, description=None):
        self.status = status

    def record_exception(self, exc):
        self.exceptions.append(exc)

    def end(self):
        self.ended = True


class FakeTracer:
    def __init__(self, span):
        self._span = span

    def start_span(self, name=None, attributes=None):
        return self._span


@pytest.fixture
def patched(monkeypatch):
    span = FakeSpan()
    detached = []
    monkeypatch.setattr(hermes, "get_tracer", lambda: FakeTracer(span))
    monkeypatch.setattr(hermes, "is_suppressed", lambda: False)
    monkeypatch.setattr(hermes, "attach_as_current", lambda s: "token")
    monkeypatch.setattr(hermes, "detach", detached.append)
    monkeypatch.setattr(hermes, "_PATCHED", False)

    run_agent = types.ModuleType("run_agent")

    class AIAgent:
        session_id = "s1"
        model = "m1"

        def run_conversation(self, user_message=""):
            raise KeyboardInterrupt

    run_agent.AIAgent = AIAgent
    monkeypatch.setitem(sys.modules, "run_agent", run_agent)

    tools = types.ModuleType("tools")
    registry = types.ModuleType("tools.registry")

    class ToolRegistry:
        def dispatch(self, name, args, **kwargs):
            raise KeyboardInterrupt

    registry.ToolRegistry = ToolRegistry
    tools.registry = registry
    monkeypatch.setitem(sys.modules, "tools", tools)
    monkeypatch.setitem(sys.modules, "tools.registry", registry)

    hermes._patch_hermes()
    return span, detached, AIAgent, ToolRegistry


def test_run_conversation_interrupt_ends_span_and_detaches(patched):
    span, detached, agent_cls, _ = patched
    with pytest.raises(KeyboardInterrupt):
        agent_cls().run_conversation("hi")
    assert span.ended
    assert span.status == StatusCode.ERROR
    assert detached == ["token"]


def test_tool_dispatch_interrupt_ends_span_and_detaches(patched):
    span, detached, _, registry_cls = patched
    with pytest.raises(KeyboardInterrupt):
        registry_cls().dispatch("search", {})
    assert span.ended
    assert span.status == StatusCode.ERROR
    assert detached == ["token"]
