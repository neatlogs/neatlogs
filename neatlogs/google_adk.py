"""
Neatlogs Google ADK wrapper.

Usage:
    >>> import neatlogs
    >>> from google.adk.runners import Runner
    >>> runner = neatlogs.wrap(Runner(agent=my_agent, app_name="my_app"))
    >>> # runner.run() / runner.run_async() are now traced
"""

import logging
import threading
import time
from typing import Any

from opentelemetry.trace import StatusCode

from ._wrap_utils import attach_as_current, detach, get_tracer, serialize

logger = logging.getLogger(__name__)

_ADK_BIND_LOCK = threading.RLock()
_ADK_BOUND = False
_ADK_RANGE_WARNED = False
_ADK_LEGACY_MODEL_SPANS = False
_PATCHED_MODELS: set = set()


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


def _adk_outside_instrumented_range() -> tuple[str, str] | None:
    """Return (installed, supported) when the installed google-adk is unsupported.

    The OpenInference ADK instrumentor is what produces the agent and model
    spans, and it instruments nothing outside its supported range: below that
    range a wrapped runner yielded one span with no model call, output or
    token usage, with only a dependency warning to show for it.
    """
    try:
        import importlib.metadata as metadata

        from openinference.instrumentation import google_adk as openinference_adk
    except Exception:
        return None

    declared = getattr(openinference_adk, "_instruments", None)
    if not declared:
        return None
    spec = declared[0] if isinstance(declared, (list, tuple)) else declared
    if not isinstance(spec, str) or not spec.strip():
        return None

    try:
        from packaging.requirements import Requirement
        from packaging.version import Version

        installed = metadata.version("google-adk")
        if Version(installed) in Requirement(spec.strip()).specifier:
            return None
    except Exception:
        return None
    return installed, spec.strip()


def _last_content_text(contents: Any) -> str:
    """Flatten the last request content to text."""
    try:
        last = contents[-1] if contents else None
    except Exception:
        return ""
    parts = getattr(last, "parts", None) or []
    return "\n".join(getattr(part, "text", "") or "" for part in parts)[:10000]


def _response_text(response: Any) -> str:
    content = getattr(response, "content", None)
    parts = getattr(content, "parts", None) or []
    return "".join(getattr(part, "text", "") or "" for part in parts)


def _instrument_runner_model(runner: Any) -> None:
    """Record the model call ourselves when the ADK instrumentor supports nothing.

    ADK models subclass ``BaseLlm`` and override ``generate_content_async``, so
    the patch goes on the instance the agent actually calls. Only used outside
    the instrumentor's range, so the two never both emit a model span.
    """
    agent = getattr(runner, "agent", None)
    model = getattr(agent, "model", None)
    if model is None or id(model) in _PATCHED_MODELS:
        return
    original = getattr(model, "generate_content_async", None)
    if original is None:
        return

    async def generate_content_async(llm_request, stream=False):
        tracer = get_tracer()
        name = getattr(llm_request, "model", None) or getattr(model, "model", None)
        attributes = {
            "openinference.span.kind": "LLM",
            "neatlogs.span.kind": "llm",
            "neatlogs.llm.provider": "google_adk",
            "neatlogs.llm.model_name": str(name or ""),
            "neatlogs.llm.is_streaming": bool(stream),
        }
        prompt = _last_content_text(getattr(llm_request, "contents", None))
        if prompt:
            attributes["input.value"] = prompt
        span = tracer.start_span(name="google_adk.llm.generate_content", attributes=attributes)
        start = time.perf_counter()
        texts = []
        usage = None
        failure = None
        try:
            async for response in original(llm_request, stream=stream):
                usage = getattr(response, "usage_metadata", None) or usage
                text = _response_text(response)
                if text:
                    texts.append(text)
                yield response
        except GeneratorExit:
            raise
        except BaseException as exc:
            failure = exc
            span.set_status(StatusCode.ERROR, str(exc))
            span.record_exception(exc)
            raise
        finally:
            if texts:
                span.set_attribute("output.value", "".join(texts)[:10000])
            if usage is not None:
                prompt_tokens = getattr(usage, "prompt_token_count", None)
                output_tokens = getattr(usage, "candidates_token_count", None)
                total_tokens = getattr(usage, "total_token_count", None)
                if prompt_tokens:
                    span.set_attribute("neatlogs.llm.usage.input_tokens", int(prompt_tokens))
                if output_tokens:
                    span.set_attribute("neatlogs.llm.usage.output_tokens", int(output_tokens))
                if total_tokens:
                    span.set_attribute("neatlogs.llm.usage.total_tokens", int(total_tokens))
            span.set_attribute(
                "neatlogs.llm.metrics.duration_ms",
                round((time.perf_counter() - start) * 1000, 3),
            )
            if failure is None:
                span.set_status(StatusCode.OK)
            span.end()

    # ADK models are pydantic models: bypass field validation for the swap.
    object.__setattr__(model, "generate_content_async", generate_content_async)
    _PATCHED_MODELS.add(id(model))


def _warn_once_outside_instrumented_range() -> None:
    global _ADK_RANGE_WARNED
    if _ADK_RANGE_WARNED:
        return
    outside = _adk_outside_instrumented_range()
    if outside is None:
        return
    installed, supported = outside
    global _ADK_LEGACY_MODEL_SPANS
    _ADK_LEGACY_MODEL_SPANS = True
    _ADK_RANGE_WARNED = True
    logger.warning(
        "[neatlogs] google-adk %s is outside the range the ADK instrumentor supports (%s), "
        "so Neatlogs records the runner and model spans itself. Upgrade google-adk to %s "
        "for full agent-level tracing.",
        installed,
        supported,
        supported,
    )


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
        _warn_once_outside_instrumented_range()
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
    attrs = {
        "neatlogs.span.kind": "workflow",
        # OpenInference consumers (and Neatlogs' own span-kind tests) read this key.
        "openinference.span.kind": "WORKFLOW",
    }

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


def _collect_events(events) -> tuple:
    """Consume a generator/iterator of events, collecting them and extracting attributes."""
    collected = []
    total_input_tokens = 0
    total_output_tokens = 0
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

        # Token usage from event actions
        actions = getattr(event, "actions", None)
        if actions:
            for action in (actions if isinstance(actions, list) else [actions]):
                usage = getattr(action, "usage_metadata", None) or getattr(action, "usage", None)
                if usage:
                    input_t = getattr(usage, "prompt_token_count", None) or getattr(
                        usage, "input_tokens", 0
                    )
                    output_t = getattr(usage, "candidates_token_count", None) or getattr(
                        usage, "output_tokens", 0
                    )
                    if input_t:
                        total_input_tokens += input_t
                    if output_t:
                        total_output_tokens += output_t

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

    attrs = {}
    if total_input_tokens:
        attrs["neatlogs.llm.token_count.prompt"] = total_input_tokens
    if total_output_tokens:
        attrs["neatlogs.llm.token_count.completion"] = total_output_tokens
    if total_input_tokens and total_output_tokens:
        attrs["neatlogs.llm.token_count.total"] = total_input_tokens + total_output_tokens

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
    total_input_tokens = 0
    total_output_tokens = 0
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

        actions = getattr(event, "actions", None)
        if actions:
            for action in (actions if isinstance(actions, list) else [actions]):
                usage = getattr(action, "usage_metadata", None) or getattr(action, "usage", None)
                if usage:
                    input_t = getattr(usage, "prompt_token_count", None) or getattr(
                        usage, "input_tokens", 0
                    )
                    output_t = getattr(usage, "candidates_token_count", None) or getattr(
                        usage, "output_tokens", 0
                    )
                    if input_t:
                        total_input_tokens += input_t
                    if output_t:
                        total_output_tokens += output_t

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

    attrs = {}
    if total_input_tokens:
        attrs["neatlogs.llm.token_count.prompt"] = total_input_tokens
    if total_output_tokens:
        attrs["neatlogs.llm.token_count.completion"] = total_output_tokens
    if total_input_tokens and total_output_tokens:
        attrs["neatlogs.llm.token_count.total"] = total_input_tokens + total_output_tokens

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
        if _ADK_LEGACY_MODEL_SPANS:
            _instrument_runner_model(runner)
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
        if _ADK_LEGACY_MODEL_SPANS:
            _instrument_runner_model(runner)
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
