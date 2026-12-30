"""
Neatlogs Google ADK wrapper.

Usage:
    >>> import neatlogs
    >>> from google.adk.runners import Runner
    >>> runner = neatlogs.wrap(Runner(agent=my_agent, app_name="my_app"))
    >>> # runner.run() / runner.run_async() are now traced
"""

import threading
import time
from typing import Any

from opentelemetry.trace import StatusCode

from ._wrap_utils import attach_as_current, detach, get_tracer, serialize
from .core.google_usage import COMPLETION_INCLUDES_REASONING, google_completion_tokens

_ADK_BIND_LOCK = threading.RLock()
_ADK_BOUND = False


class _ContextualGoogleADKTracer:
    def __init__(self, scope: str, version: str | None, schema_url: str | None, attributes: Any):
        self._scope = scope
        self._version = version
        self._schema_url = schema_url
        self._attributes = attributes

    def _tracer(self):
        from opentelemetry import trace as trace_api

        from ._wrap_utils import get_neatlogs_provider
        from .instrumentation.openinference_isolation import provider_for_openinference

        provider = get_neatlogs_provider()
        if provider is None:
            return trace_api.NoOpTracerProvider().get_tracer(self._scope)
        return provider_for_openinference(provider).get_tracer(
            self._scope,
            self._version,
            self._schema_url,
            self._attributes,
        )

    def start_span(self, *args: Any, **kwargs: Any):
        return self._tracer().start_span(*args, **kwargs)

    def start_as_current_span(self, *args: Any, **kwargs: Any):
        return self._tracer().start_as_current_span(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tracer(), name)


class _ContextualGoogleADKProvider:
    def get_tracer(
        self,
        instrumenting_module_name: str,
        instrumenting_library_version: str | None = None,
        schema_url: str | None = None,
        attributes: Any = None,
    ) -> _ContextualGoogleADKTracer:
        return _ContextualGoogleADKTracer(
            instrumenting_module_name,
            instrumenting_library_version,
            schema_url,
            attributes,
        )


def wrap_google_adk(runner: Any) -> Any:
    """
    Wrap a Google ADK Runner instance. Patches run() and run_async() to emit the
    user-facing WORKFLOW span and activates ADK's official OpenInference
    instrumentor on the current Neatlogs tracer provider.
    Returns the same runner instance.
    """
    _ensure_google_adk_bound()

    if getattr(runner, "_neatlogs_patched", False):
        return runner

    _patch_run(runner)
    _patch_run_async(runner)
    return runner


def _ensure_google_adk_bound() -> bool:
    """Bind ADK OpenInference instrumentation to the provider active now."""
    from opentelemetry.sdk.trace import TracerProvider

    from ._wrap_utils import get_neatlogs_provider
    from .instrumentation.openinference_isolation import provider_for_openinference

    provider = get_neatlogs_provider()
    if not isinstance(provider, TracerProvider):
        return False

    global _ADK_BOUND
    with _ADK_BIND_LOCK:
        if _ADK_BOUND:
            return True

        try:
            from openinference.instrumentation.google_adk import GoogleADKInstrumentor
        except Exception:
            return False

        instrumentor = GoogleADKInstrumentor()
        if getattr(instrumentor, "_is_instrumented_by_opentelemetry", False):
            instrumentor.uninstrument()
        instrumentor.instrument(
            tracer_provider=provider_for_openinference(_ContextualGoogleADKProvider())
        )
        _ADK_BOUND = True
        return True


def _reset_google_adk_binding() -> None:
    """Clear ADK provider binding state after SDK shutdown."""
    global _ADK_BOUND
    with _ADK_BIND_LOCK:
        if not _ADK_BOUND:
            return
        try:
            from openinference.instrumentation.google_adk import GoogleADKInstrumentor

            GoogleADKInstrumentor().uninstrument()
        except Exception:
            pass
        _ADK_BOUND = False


def _get_runner_attributes(runner: Any) -> dict:
    """Extract runner metadata as span attributes."""
    attrs = {"neatlogs.span.kind": "workflow"}

    app_name = getattr(runner, "app_name", None)
    if app_name:
        attrs["neatlogs.workflow.name"] = app_name

    agent = getattr(runner, "agent", None)
    if agent:
        agent_name = getattr(agent, "name", None)
        if agent_name:
            attrs["neatlogs.agent.name"] = agent_name
        model = getattr(agent, "model", None)
        if model:
            attrs["neatlogs.llm.model_name"] = str(model)

    return attrs


def _new_usage_totals() -> dict:
    """Running token totals for one run; ``None`` means the provider did not report it."""
    return {"prompt": None, "candidates": None, "thoughts": None, "total": None}


def _reported(usage: Any, *names: str) -> Any:
    """First of ``names`` that ``usage`` actually reports, an explicit 0 included."""
    for name in names:
        value = getattr(usage, name, None)
        if value is not None:
            return value
    return None


def _accumulate_usage(totals: dict, usage: Any) -> None:
    for key, names in (
        ("prompt", ("prompt_token_count", "input_tokens")),
        ("candidates", ("candidates_token_count", "output_tokens")),
        ("thoughts", ("thoughts_token_count", "reasoning_tokens")),
        ("total", ("total_token_count",)),
    ):
        value = _reported(usage, *names)
        if value is None:
            continue
        totals[key] = value if totals[key] is None else totals[key] + value


def _usage_attributes(totals: dict) -> dict:
    """Map Gemini usage totals onto the shared token-count convention."""
    attrs = {}
    prompt = totals["prompt"]
    thoughts = totals["thoughts"]
    completion = google_completion_tokens(totals["candidates"], thoughts)

    if prompt is not None:
        attrs["neatlogs.llm.token_count.prompt"] = prompt
    if completion is not None:
        attrs["neatlogs.llm.token_count.completion"] = completion
        if thoughts:
            attrs[COMPLETION_INCLUDES_REASONING] = True
    if thoughts is not None:
        attrs["neatlogs.llm.token_count.reasoning"] = thoughts

    total = totals["total"]
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    if total is not None:
        attrs["neatlogs.llm.token_count.total"] = total

    return attrs


def _collect_events(events) -> tuple:
    """Consume a generator/iterator of events, collecting them and extracting attributes."""
    collected = []
    usage_totals = _new_usage_totals()
    last_content = None
    tool_calls = []
    author = None

    for event in events:
        collected.append(event)

        content = getattr(event, "content", None)
        if content:
            last_content = content

        event_author = getattr(event, "author", None)
        if event_author:
            author = event_author

        # Token usage: ADK reports it on the event itself; older versions put it on the actions
        usage = getattr(event, "usage_metadata", None)
        if usage is not None:
            _accumulate_usage(usage_totals, usage)
        actions = getattr(event, "actions", None)
        if actions:
            for action in (actions if isinstance(actions, list) else [actions]):
                action_usage = getattr(action, "usage_metadata", None) or getattr(
                    action, "usage", None
                )
                if action_usage is not None:
                    _accumulate_usage(usage_totals, action_usage)

        # Tool use from function calls
        parts = None
        if content and hasattr(content, "parts"):
            parts = content.parts
        elif hasattr(event, "parts"):
            parts = event.parts

        if parts:
            for part in parts:
                fn_call = getattr(part, "function_call", None)
                if fn_call:
                    tool_calls.append(
                        {
                            "name": getattr(fn_call, "name", ""),
                            "arguments": serialize(getattr(fn_call, "args", {})),
                        }
                    )

    attrs = _usage_attributes(usage_totals)

    if last_content:
        text_parts = []
        if hasattr(last_content, "parts"):
            for part in last_content.parts:
                text = getattr(part, "text", None)
                if text:
                    text_parts.append(text)
        if text_parts:
            attrs["output.value"] = "\n".join(text_parts)

    if author:
        attrs["neatlogs.agent.name"] = str(author)

    for i, tc in enumerate(tool_calls):
        attrs[f"neatlogs.llm.tool_calls.{i}.name"] = tc["name"]
        attrs[f"neatlogs.llm.tool_calls.{i}.arguments"] = tc["arguments"]

    return collected, attrs


async def _collect_events_async(events) -> tuple:
    """Async version of _collect_events."""
    collected = []
    usage_totals = _new_usage_totals()
    last_content = None
    tool_calls = []
    author = None

    async for event in events:
        collected.append(event)

        content = getattr(event, "content", None)
        if content:
            last_content = content

        event_author = getattr(event, "author", None)
        if event_author:
            author = event_author

        # Token usage: ADK reports it on the event itself; older versions put it on the actions
        usage = getattr(event, "usage_metadata", None)
        if usage is not None:
            _accumulate_usage(usage_totals, usage)
        actions = getattr(event, "actions", None)
        if actions:
            for action in (actions if isinstance(actions, list) else [actions]):
                action_usage = getattr(action, "usage_metadata", None) or getattr(
                    action, "usage", None
                )
                if action_usage is not None:
                    _accumulate_usage(usage_totals, action_usage)

        parts = None
        if content and hasattr(content, "parts"):
            parts = content.parts
        elif hasattr(event, "parts"):
            parts = event.parts

        if parts:
            for part in parts:
                fn_call = getattr(part, "function_call", None)
                if fn_call:
                    tool_calls.append(
                        {
                            "name": getattr(fn_call, "name", ""),
                            "arguments": serialize(getattr(fn_call, "args", {})),
                        }
                    )

    attrs = _usage_attributes(usage_totals)

    if last_content:
        text_parts = []
        if hasattr(last_content, "parts"):
            for part in last_content.parts:
                text = getattr(part, "text", None)
                if text:
                    text_parts.append(text)
        if text_parts:
            attrs["output.value"] = "\n".join(text_parts)

    if author:
        attrs["neatlogs.agent.name"] = str(author)

    for i, tc in enumerate(tool_calls):
        attrs[f"neatlogs.llm.tool_calls.{i}.name"] = tc["name"]
        attrs[f"neatlogs.llm.tool_calls.{i}.arguments"] = tc["arguments"]

    return collected, attrs


def _patch_run(runner: Any) -> None:
    """Patch Runner.run() (synchronous generator)."""
    if not hasattr(runner, "run"):
        return

    orig_run = runner.run

    def patched_run(*args, **kwargs):
        _ensure_google_adk_bound()
        tracer = get_tracer()
        attrs = _get_runner_attributes(runner)

        user_id = kwargs.get("user_id")
        if user_id:
            attrs["neatlogs.user.id"] = str(user_id)
        session_id = kwargs.get("session_id")
        if session_id:
            attrs["neatlogs.session.id"] = str(session_id)

        new_message = kwargs.get("new_message")
        if new_message:
            if hasattr(new_message, "parts"):
                text_parts = [
                    getattr(p, "text", "") for p in new_message.parts if getattr(p, "text", None)
                ]
                if text_parts:
                    attrs["input.value"] = "\n".join(text_parts)
            else:
                attrs["input.value"] = str(new_message)

        span = tracer.start_span(name="google_adk.runner.run", attributes=attrs)
        token = attach_as_current(span)
        start = time.perf_counter()
        event_attrs = {}
        failure = None

        try:
            events = orig_run(*args, **kwargs)
            collected, event_attrs = _collect_events(events)
        except BaseException as exc:
            failure = exc
            span.set_status(StatusCode.ERROR, str(exc))
            span.record_exception(exc)
            raise
        finally:
            detach(token)
            duration_ms = (time.perf_counter() - start) * 1000
            for attr_name, value in event_attrs.items():
                span.set_attribute(attr_name, value)
            span.set_attribute("neatlogs.llm.metrics.duration_ms", round(duration_ms, 3))
            if failure is None:
                span.set_status(StatusCode.OK)
            span.end()

        return iter(collected)

    runner.run = patched_run
    runner._neatlogs_patched = True


def _patch_run_async(runner: Any) -> None:
    """Patch Runner.run_async() (async generator)."""
    if not hasattr(runner, "run_async"):
        return

    instance_run_async = vars(runner).get("run_async")

    # Must itself be an async GENERATOR (use yield), because callers consume
    # run_async() with `async for`. A plain `async def` would return a coroutine
    # and break iteration. We stream events through, then finalize the span.
    async def patched_run_async(*args, **kwargs):
        _ensure_google_adk_bound()
        tracer = get_tracer()
        attrs = _get_runner_attributes(runner)

        user_id = kwargs.get("user_id")
        if user_id:
            attrs["neatlogs.user.id"] = str(user_id)
        session_id = kwargs.get("session_id")
        if session_id:
            attrs["neatlogs.session.id"] = str(session_id)

        new_message = kwargs.get("new_message")
        if new_message:
            if hasattr(new_message, "parts"):
                text_parts = [
                    getattr(p, "text", "") for p in new_message.parts if getattr(p, "text", None)
                ]
                if text_parts:
                    attrs["input.value"] = "\n".join(text_parts)
            else:
                attrs["input.value"] = str(new_message)

        span = tracer.start_span(name="google_adk.runner.run_async", attributes=attrs)
        token = attach_as_current(span)
        start = time.perf_counter()

        collected = []
        failure = None
        try:
            # Stream events to the caller as they arrive (keeps run_async an async
            # generator), buffering them so we can extract span attrs at the end.
            run_async = instance_run_async
            if run_async is None:
                run_async = type(runner).run_async.__get__(runner, type(runner))
            async for event in run_async(*args, **kwargs):
                collected.append(event)
                yield event
        except BaseException as exc:
            failure = exc
            span.set_status(StatusCode.ERROR, str(exc))
            span.record_exception(exc)
            raise
        finally:
            detach(token)
            duration_ms = (time.perf_counter() - start) * 1000
            _, event_attrs = _collect_events(iter(collected))
            for attr_name, value in event_attrs.items():
                span.set_attribute(attr_name, value)
            span.set_attribute("neatlogs.llm.metrics.duration_ms", round(duration_ms, 3))
            if failure is None:
                span.set_status(StatusCode.OK)
            span.end()

    runner.run_async = patched_run_async
