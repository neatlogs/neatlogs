"""
Neatlogs LangChain/LangGraph callback handler.

Usage:
    >>> import neatlogs
    >>> handler = neatlogs.langchain_handler()
    >>> result = chain.invoke(input, config={"callbacks": [handler]})

Works with LangChain, LangGraph, and any framework using LangChain callbacks
(e.g., Deep Agents).
"""

import inspect
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Iterator, List, Optional
from uuid import UUID, uuid4

from opentelemetry import context as otel_context
from opentelemetry import trace as otel_trace
from opentelemetry.trace import StatusCode

from ._wrap_utils import (
    _ROOT_KINDS,
    _auto_root_enabled,
    _resolve_root_workflow_name,
    get_tracer,
    serialize,
)


def _span_in_ctx(span: Any, base_ctx: Any):
    """
    Return a context with ``span`` as the active OTel span, derived from
    ``base_ctx``. Children created with this context nest under ``span``, and
    user @span / trace() / log() inside the run nest correctly too.
    """
    return otel_trace.set_span_in_context(span, base_ctx)


def _is_recording(ctx: Any) -> bool:
    """True if ``ctx`` carries an active, recording NEATLOGS span to nest under.

    A foreign span (a user's own OTel/Langfuse tracer active in the same process)
    does NOT count — nesting under it would give our span a parent that never
    reaches the neatlogs backend (dangling parent → no root → trace never
    finalizes). Only neatlogs-created spans (scope 'neatlogs.*') are valid parents."""
    span = otel_trace.get_current_span(ctx)
    try:
        if not (span and span.is_recording()):
            return False
        from ._wrap_utils import _is_neatlogs_span

        return _is_neatlogs_span(span)
    except Exception:
        return False


try:
    from langchain_core.callbacks import AsyncCallbackHandler, BaseCallbackHandler
    from langchain_core.messages import BaseMessage
    from langchain_core.outputs import LLMResult
except ImportError:
    raise ImportError(
        "langchain-core is required for neatlogs.langchain_handler(). "
        "Install it with: pip install langchain-core"
    )


def _set_invocation_params(span: Any, kwargs: Dict[str, Any]) -> None:
    """Extract and set invocation parameters on span."""
    invocation_params = kwargs.get("invocation_params", {})
    if not invocation_params:
        return

    # Store raw invocation_parameters as JSON (backend maps this)
    span.set_attribute("neatlogs.llm.invocation_parameters", serialize(invocation_params))

    # Also set individual params for structured queries
    param_mapping = {
        "temperature": "neatlogs.llm.temperature",
        "max_tokens": "neatlogs.llm.max_tokens",
        "max_output_tokens": "neatlogs.llm.max_tokens",
        "top_p": "neatlogs.llm.top_p",
        "top_k": "neatlogs.llm.top_k",
        "frequency_penalty": "neatlogs.llm.frequency_penalty",
        "presence_penalty": "neatlogs.llm.presence_penalty",
    }

    for param, attr_name in param_mapping.items():
        val = invocation_params.get(param)
        if val is not None:
            span.set_attribute(attr_name, val)

    stop = invocation_params.get("stop")
    if stop is not None:
        span.set_attribute(
            "neatlogs.llm.stop_sequences", serialize(stop) if isinstance(stop, list) else str(stop)
        )

    if invocation_params.get("stream") or invocation_params.get("streaming"):
        span.set_attribute("neatlogs.llm.is_streaming", True)

    # Tools/functions from invocation params
    tools = invocation_params.get("tools") or invocation_params.get("functions")
    if tools:
        for i, tool in enumerate(tools):
            if isinstance(tool, dict):
                fn = tool.get("function", tool)
                name = fn.get("name", "")
                if name:
                    span.set_attribute(f"neatlogs.llm.tools.{i}.name", name)
                desc = fn.get("description")
                if desc:
                    span.set_attribute(f"neatlogs.llm.tools.{i}.description", desc)
                params = fn.get("parameters")
                if params:
                    span.set_attribute(f"neatlogs.llm.tools.{i}.input_schema", serialize(params))


def _normalize_token_usage(usage: Any) -> Dict[str, Any]:
    """Normalize provider-specific and LangChain-standard token usage keys."""
    if not isinstance(usage, dict):
        return {}

    normalized: Dict[str, Any] = {}
    aliases = {
        "prompt_tokens": ("prompt_tokens", "input_tokens", "prompt_token_count"),
        "completion_tokens": (
            "completion_tokens",
            "output_tokens",
            "candidates_token_count",
        ),
        "total_tokens": ("total_tokens", "total_token_count"),
        "cache_read_input_tokens": (
            "cache_read_input_tokens",
            "cached_content_token_count",
        ),
        "cache_creation_input_tokens": ("cache_creation_input_tokens",),
        "reasoning_tokens": ("reasoning_tokens", "thoughts_token_count"),
    }
    for target, sources in aliases.items():
        for source in sources:
            value = usage.get(source)
            if value is not None:
                normalized[target] = value
                break

    input_details = usage.get("input_token_details") or {}
    if isinstance(input_details, dict):
        if (
            "cache_read_input_tokens" not in normalized
            and input_details.get("cache_read") is not None
        ):
            normalized["cache_read_input_tokens"] = input_details["cache_read"]
        if (
            "cache_creation_input_tokens" not in normalized
            and input_details.get("cache_creation") is not None
        ):
            normalized["cache_creation_input_tokens"] = input_details["cache_creation"]

    output_details = usage.get("output_token_details") or {}
    if (
        isinstance(output_details, dict)
        and "reasoning_tokens" not in normalized
        and output_details.get("reasoning") is not None
    ):
        normalized["reasoning_tokens"] = output_details["reasoning"]

    # Older langchain-openai leaves these only in OpenAI's own nested usage.
    for target, field, containers in (
        (
            "cache_read_input_tokens",
            "cached_tokens",
            ("prompt_tokens_details", "input_tokens_details"),
        ),
        (
            "reasoning_tokens",
            "reasoning_tokens",
            ("completion_tokens_details", "output_tokens_details"),
        ),
    ):
        for container in containers:
            details = usage.get(container)
            if target not in normalized and isinstance(details, dict):
                if details.get(field) is not None:
                    normalized[target] = details[field]

    return normalized


def _message_token_usage(response: Any) -> Dict[str, Any]:
    """Aggregate standardized usage from the top generation for each prompt."""
    aggregated: Dict[str, Any] = {}
    for gen_list in getattr(response, "generations", None) or []:
        if not gen_list:
            continue
        message = getattr(gen_list[0], "message", None)
        usage = _normalize_token_usage(getattr(message, "usage_metadata", None))
        for key, value in usage.items():
            try:
                aggregated[key] = aggregated.get(key, 0) + value
            except TypeError:
                continue
    return aggregated


def _extract_token_usage(response: Any, llm_output: Dict[str, Any]) -> Dict[str, Any]:
    """Prefer recognized llm_output fields, then fill gaps from AIMessage usage."""
    normalized: Dict[str, Any] = {}
    for raw_usage in (llm_output.get("token_usage"), llm_output.get("usage")):
        for key, value in _normalize_token_usage(raw_usage).items():
            normalized.setdefault(key, value)
    for key, value in _message_token_usage(response).items():
        normalized.setdefault(key, value)
    return normalized


class NeatlogsCallbackHandler(AsyncCallbackHandler, BaseCallbackHandler):
    """LangChain callback handler that creates neatlogs.llm.* spans.

    Inherits AsyncCallbackHandler so its callbacks are recognized by LangChain's
    AsyncCallbackManager (graph.ainvoke / model.ainvoke). The public callbacks are
    ``async def`` thin wrappers over synchronous ``_*_impl`` bodies:
      - async path: awaited on the event loop (no thread executor → callbacks
        actually fire and spans nest correctly);
      - sync path: LangChain's CallbackManager collects the returned coroutine and
        runs it, so ``.invoke()`` still works.
    Explicit callback parents take precedence; task-local ancestry also covers
    nested async calls whose callback configuration omits ``parent_run_id``.
    """

    run_inline = True

    def __init__(self, workflow_name: Optional[str] = None):
        super().__init__()
        self._spans: Dict[UUID, Any] = {}
        self._tokens: Dict[UUID, List[str]] = {}
        self._contexts: Dict[UUID, Any] = {}
        self._active_chains: ContextVar[tuple[UUID, ...]] = ContextVar(
            "neatlogs_langchain_active_chains", default=()
        )
        # Auto-root spans keyed by the run_id of the child that triggered them.
        self._auto_roots: Dict[UUID, Any] = {}
        self._workflow_name = workflow_name
        self._lost_config_forwarder = _LostConfigForwarder(self)
        self._outer_forwarders: Dict[UUID, Any] = {}
        # The LangGraph node this context runs in. A detached task keeps the node it was started from.
        self._current_node: ContextVar[Optional[UUID]] = ContextVar(
            "neatlogs_langchain_current_node", default=None
        )
        self._outer_nodes: Dict[UUID, Optional[UUID]] = {}
        _register_lost_config_hook()

    @contextmanager
    def trace_context(self) -> Iterator[None]:
        """Parent custom SDK spans to the current run for this scope."""
        from ._wrap_utils import attach_as_current, detach

        ctx = self._start_ctx(None, uuid4(), "chain")
        parent = otel_trace.get_current_span(ctx)
        if not parent.is_recording():
            yield
            return
        token = attach_as_current(parent)
        try:
            yield
        finally:
            detach(token)

    # -- Self-rooting -----------------------------------------------------------
    #
    # A LangChain run can begin with ANY callback. When it begins with a
    # non-root kind (a bare `llm.invoke()` fires on_chat_model_start / on_llm_start
    # with no chain above it; a standalone tool/retriever similarly), the span we
    # create is parentless and of a non-root kind -> the backend can't anchor the
    # trace and it never renders. To match the "just add the handler and it
    # traces" contract, open a WORKFLOW root transparently in that case. A
    # top-level CHAIN is already root-eligible, so it never needs this.

    def _start_ctx(self, parent_run_id: Optional[UUID], run_id: UUID, kind: str):
        """Resolve the context a new span should be created in, opening a
        WORKFLOW auto-root first when this is a parentless non-root span."""
        parent_ctx = self._contexts.get(parent_run_id) if parent_run_id else None
        if parent_ctx is not None:
            return parent_ctx

        current = otel_context.get_current()
        # Only a NEATLOGS span in `current` counts as a parent. If a foreign span
        # (user's own OTel/Langfuse tracer) is active, detach from it so our spans
        # form their own rooted trace instead of dangling off a parent the neatlogs
        # backend never sees. _is_recording() already ignores foreign spans.
        neatlogs_parent_active = _is_recording(current)
        base_ctx = current if neatlogs_parent_active else otel_context.Context()

        if not neatlogs_parent_active:
            from ._wrap_utils import _current_neatlogs_parent

            nl_parent = _current_neatlogs_parent()
            if nl_parent is not None:
                base_ctx = _span_in_ctx(nl_parent, base_ctx)
                neatlogs_parent_active = True

        active_contexts = [
            self._contexts[active_run_id]
            for active_run_id in self._active_chains.get()
            if active_run_id in self._contexts
        ]
        if active_contexts:
            active_spans = [otel_trace.get_current_span(ctx) for ctx in active_contexts]
            ancestor_ids = {span.get_span_context().span_id for span in active_spans}
            ancestor_ids.update(
                getattr(getattr(span, "parent", None), "span_id", None) for span in active_spans
            )
            ambient = otel_trace.get_current_span(base_ctx).get_span_context()
            # Keep newer manual spans; replace only the enclosing workflow/chain.
            if not ambient.is_valid or ambient.span_id in ancestor_ids:
                return active_contexts[-1]

        if _auto_root_enabled() and kind not in _ROOT_KINDS and not neatlogs_parent_active:
            root = get_tracer().start_span(
                name=_resolve_root_workflow_name(),
                context=base_ctx,
                attributes={"neatlogs.span.kind": "workflow", "neatlogs.auto_root": True},
            )
            self._auto_roots[run_id] = root
            return _span_in_ctx(root, base_ctx)
        return base_ctx

    def _end_auto_root(self, run_id: UUID) -> None:
        """End the auto-root (if any) opened for ``run_id``'s span."""
        root = self._auto_roots.pop(run_id, None)
        if root is not None:
            try:
                root.end()
            except Exception:
                pass

    async def on_chat_model_start(
        self,
        serialized: Dict[str, Any],
        messages: List[List[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        tracer = get_tracer()

        invocation_params = kwargs.get("invocation_params", {})
        model = ""
        for key in ("model_name", "model", "model_id"):
            model = invocation_params.get(key, "")
            if model:
                break
        serialized = serialized or {}
        if not model:
            model = serialized.get("kwargs", {}).get("model_name", "")
        if not model:
            model = serialized.get("id", [""])[-1] if serialized.get("id") else ""

        ctx = self._start_ctx(parent_run_id, run_id, "llm")

        span = tracer.start_span(
            name="langchain.chat_model",
            context=ctx,
            attributes={
                "neatlogs.span.kind": "llm",
                "neatlogs.llm.provider": "langchain",
                "neatlogs.llm.model_name": model,
            },
        )

        _set_invocation_params(span, kwargs)

        # Capture input messages
        if messages:
            idx = 0
            for msg in messages[0]:
                role = getattr(msg, "type", "unknown")
                if role == "human":
                    role = "user"
                elif role == "ai":
                    role = "assistant"
                content = getattr(msg, "content", "")
                span.set_attribute(f"neatlogs.llm.input_messages.{idx}.role", role)
                if isinstance(content, str):
                    span.set_attribute(f"neatlogs.llm.input_messages.{idx}.content", content)
                else:
                    span.set_attribute(
                        f"neatlogs.llm.input_messages.{idx}.content", serialize(content)
                    )
                idx += 1

        self._spans[run_id] = span
        self._contexts[run_id] = _span_in_ctx(span, ctx)
        self._tokens[run_id] = []

    async def on_llm_start(
        self,
        serialized: Dict[str, Any],
        prompts: List[str],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        tracer = get_tracer()

        invocation_params = kwargs.get("invocation_params", {})
        model = ""
        for key in ("model_name", "model", "model_id"):
            model = invocation_params.get(key, "")
            if model:
                break
        serialized = serialized or {}
        if not model:
            model = serialized.get("id", [""])[-1] if serialized.get("id") else ""

        ctx = self._start_ctx(parent_run_id, run_id, "llm")

        span = tracer.start_span(
            name="langchain.llm",
            context=ctx,
            attributes={
                "neatlogs.span.kind": "llm",
                "neatlogs.llm.provider": "langchain",
                "neatlogs.llm.model_name": model,
            },
        )

        _set_invocation_params(span, kwargs)

        if prompts:
            for i, prompt in enumerate(prompts):
                span.set_attribute(f"neatlogs.llm.input_messages.{i}.role", "user")
                span.set_attribute(f"neatlogs.llm.input_messages.{i}.content", prompt)

        self._spans[run_id] = span
        self._contexts[run_id] = _span_in_ctx(span, ctx)
        self._tokens[run_id] = []

    async def on_llm_new_token(
        self,
        token: str,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        if run_id in self._tokens:
            self._tokens[run_id].append(token)

    async def on_llm_end(
        self,
        response: "LLMResult",
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        span = self._spans.pop(run_id, None)
        self._contexts.pop(run_id, None)
        self._tokens.pop(run_id, None)
        if not span:
            return

        if response.generations:
            for gen_list in response.generations:
                if gen_list:
                    gen = gen_list[0]
                    text = getattr(gen, "text", "")
                    if text:
                        span.set_attribute("neatlogs.llm.output_messages.0.role", "assistant")
                        span.set_attribute("neatlogs.llm.output_messages.0.content", text)

                    message = getattr(gen, "message", None)
                    if message:
                        content = getattr(message, "content", "")
                        if content and not text:
                            span.set_attribute("neatlogs.llm.output_messages.0.role", "assistant")
                            span.set_attribute(
                                "neatlogs.llm.output_messages.0.content",
                                content if isinstance(content, str) else serialize(content),
                            )

                        tool_calls = getattr(message, "tool_calls", None)
                        if tool_calls:
                            for j, tc in enumerate(tool_calls):
                                span.set_attribute(
                                    f"neatlogs.llm.tool_calls.{j}.name", tc.get("name", "")
                                )
                                span.set_attribute(
                                    f"neatlogs.llm.tool_calls.{j}.arguments",
                                    serialize(tc.get("args", {})),
                                )
                                if tc.get("id"):
                                    span.set_attribute(f"neatlogs.llm.tool_calls.{j}.id", tc["id"])

                            # Structured output / function-calling: the model answered
                            # with a tool call and NO text content. Mirror it into the
                            # standard output-message content so the span shows an output
                            # (the tool call IS the output here). Skip if content was set.
                            if not text and not content:
                                rendered = "\n".join(
                                    f"{tc.get('name', '')}({serialize(tc.get('args', {}))})"
                                    for tc in tool_calls
                                )
                                span.set_attribute(
                                    "neatlogs.llm.output_messages.0.role", "assistant"
                                )
                                span.set_attribute(
                                    "neatlogs.llm.output_messages.0.content", rendered
                                )

                        thinking_blocks = getattr(message, "thinking_blocks", None)
                        if thinking_blocks:
                            thinking_text = "".join(
                                block.get("thinking", "")
                                for block in thinking_blocks
                                if isinstance(block, dict)
                            )
                            if thinking_text:
                                span.set_attribute(
                                    "neatlogs.llm.output_messages.0.thinking", thinking_text
                                )

                    gen_info = getattr(gen, "generation_info", None) or {}
                    finish_reason = gen_info.get("finish_reason")
                    if finish_reason:
                        span.set_attribute("neatlogs.llm.finish_reason", finish_reason)

        # Token usage
        llm_output = getattr(response, "llm_output", None) or {}
        token_usage = _extract_token_usage(response, llm_output)
        if token_usage:
            if "prompt_tokens" in token_usage:
                span.set_attribute("neatlogs.llm.token_count.prompt", token_usage["prompt_tokens"])
            if "completion_tokens" in token_usage:
                span.set_attribute(
                    "neatlogs.llm.token_count.completion", token_usage["completion_tokens"]
                )
            if "total_tokens" in token_usage:
                span.set_attribute("neatlogs.llm.token_count.total", token_usage["total_tokens"])
            if "cache_read_input_tokens" in token_usage:
                span.set_attribute(
                    "neatlogs.llm.token_count.cache_read", token_usage["cache_read_input_tokens"]
                )
            if "cache_creation_input_tokens" in token_usage:
                span.set_attribute(
                    "neatlogs.llm.token_count.cache_write",
                    token_usage["cache_creation_input_tokens"],
                )
            if "reasoning_tokens" in token_usage:
                span.set_attribute(
                    "neatlogs.llm.token_count.reasoning", token_usage["reasoning_tokens"]
                )

        model_name = llm_output.get("model_name") or llm_output.get("model")
        if model_name:
            span.set_attribute("neatlogs.llm.model_name", model_name)

        span.set_status(StatusCode.OK)
        span.end()
        self._end_auto_root(run_id)

    async def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        span = self._spans.pop(run_id, None)
        self._contexts.pop(run_id, None)
        self._tokens.pop(run_id, None)
        if not span:
            return
        span.set_status(StatusCode.ERROR, str(error))
        span.record_exception(error)
        span.end()
        self._end_auto_root(run_id)

    async def on_chain_start(
        self,
        serialized: Dict[str, Any],
        inputs: Dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        tracer = get_tracer()
        serialized = serialized or {}
        class_name = serialized.get("id", [""])[-1] if serialized.get("id") else None

        # Collapse LangGraph/LangChain plumbing chains. A single node fires several
        # nested on_chain_start events: the real node boundary (tagged "graph:step:N")
        # plus the internal RunnableSequence steps that make up the node (tagged
        # "seq:step:N") and hidden helpers (tagged "langsmith:hidden"). Emitting a span
        # for each shows the same node 4-6x. Keep only the graph:step node span (and
        # ordinary non-graph chains); skip the seq:step / hidden ones, but forward the
        # parent context so the real work (LLM call) still nests under the node span.
        tag_list = tags or []
        is_internal = any(
            t == "langsmith:hidden" or str(t).startswith("seq:step:") for t in tag_list
        )
        if is_internal:
            passthrough = self._contexts.get(parent_run_id) if parent_run_id else None
            if passthrough is not None:
                self._contexts[run_id] = passthrough
            return

        # LangGraph passes the node name in metadata["langgraph_node"]; without it
        # every node is a generic "langchain.chain.chain". Use the bare node name as
        # the span name (what users expect to see) and stamp neatlogs.langgraph.node
        # (the attribute the backend reads).
        # Otherwise use the run name LangChain passes (run_name, or a graph's compile(name=...),
        # "LangGraph" by default): LangGraph 1.x sends no serialized class at all.
        langgraph_node = (metadata or {}).get("langgraph_node")
        run_name = kwargs.get("name")
        if langgraph_node:
            span_name = langgraph_node
        elif run_name and run_name != class_name:
            span_name = run_name
        else:
            span_name = f"langchain.chain.{class_name or 'chain'}"

        ctx = self._start_ctx(parent_run_id, run_id, "chain")

        span = tracer.start_span(
            name=span_name,
            context=ctx,
            attributes={
                "neatlogs.span.kind": "chain",
            },
        )

        if langgraph_node:
            span.set_attribute("neatlogs.langgraph.node", langgraph_node)

        if inputs:
            span.set_attribute("input.value", serialize(inputs))

        self._spans[run_id] = span
        span_ctx = _span_in_ctx(span, ctx)
        self._contexts[run_id] = span_ctx
        self._active_chains.set((*self._active_chains.get(), run_id))
        # Only LangGraph nodes: they end before control returns to the caller. A streamed chain
        # shares the caller's context, so it would claim the caller's own later calls.
        if langgraph_node and _active_forwarder.get() is not self._lost_config_forwarder:
            self._outer_forwarders[run_id] = _active_forwarder.get()
            _active_forwarder.set(self._lost_config_forwarder)
        # Chains inside a node carry its name too; only the "graph:step:N" run is the node itself.
        if langgraph_node and (
            self._current_node.get() is None
            or any(str(t).startswith("graph:step:") for t in tag_list)
        ):
            self._outer_nodes[run_id] = self._current_node.get()
            self._current_node.set(run_id)

    def _detach_ctx(self, run_id: UUID) -> None:
        """Remove task-local ancestry without resetting cross-context tokens."""
        self._active_chains.set(tuple(run for run in self._active_chains.get() if run != run_id))
        if run_id in self._outer_forwarders:
            outer = self._outer_forwarders.pop(run_id)
            if _active_forwarder.get() is self._lost_config_forwarder:
                _active_forwarder.set(outer)

        if run_id in self._outer_nodes:
            outer_node = self._outer_nodes.pop(run_id)
            if self._current_node.get() == run_id:
                self._current_node.set(outer_node)

    def _in_live_node(self) -> bool:
        return self._current_node.get() in self._contexts

    async def on_chain_end(
        self,
        outputs: Dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        self._detach_ctx(run_id)
        span = self._spans.pop(run_id, None)
        self._contexts.pop(run_id, None)
        if not span:
            return

        if outputs:
            span.set_attribute("output.value", serialize(outputs))

        span.set_status(StatusCode.OK)
        span.end()
        self._end_auto_root(run_id)

    async def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        self._detach_ctx(run_id)
        span = self._spans.pop(run_id, None)
        self._contexts.pop(run_id, None)
        if not span:
            return
        span.set_status(StatusCode.ERROR, str(error))
        span.record_exception(error)
        span.end()
        self._end_auto_root(run_id)

    # -- Retriever callbacks ---------------------------------------------------

    async def on_retriever_start(
        self,
        serialized: Dict[str, Any],
        query: str,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        tracer = get_tracer()
        name = (serialized or {}).get("name") or (
            (serialized or {}).get("id", [""])[-1] if (serialized or {}).get("id") else "retriever"
        )
        ctx = self._start_ctx(parent_run_id, run_id, "retriever")

        span = tracer.start_span(
            name=f"langchain.retriever.{name}",
            context=ctx,
            attributes={"neatlogs.span.kind": "retriever", "neatlogs.retriever.name": str(name)},
        )
        if query:
            span.set_attribute("neatlogs.retriever.query", str(query))
        if tags:
            span.set_attribute("neatlogs.tags", ",".join(tags))
        self._spans[run_id] = span
        self._contexts[run_id] = _span_in_ctx(span, ctx)

    async def on_retriever_end(
        self,
        documents: Any,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        span = self._spans.pop(run_id, None)
        self._contexts.pop(run_id, None)
        if not span:
            return
        try:
            span.set_attribute("neatlogs.retriever.document_count", len(documents))
        except TypeError:
            pass
        if documents:
            for i, doc in enumerate(documents):
                content = getattr(doc, "page_content", None)
                if content:
                    span.set_attribute(f"neatlogs.retriever.documents.{i}.content", str(content))
        span.set_status(StatusCode.OK)
        span.end()
        self._end_auto_root(run_id)

    async def on_retriever_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        span = self._spans.pop(run_id, None)
        self._contexts.pop(run_id, None)
        if not span:
            return
        span.set_status(StatusCode.ERROR, str(error))
        span.record_exception(error)
        span.end()
        self._end_auto_root(run_id)

    # -- Agent action / finish (annotate the active chain span) ----------------

    async def on_agent_action(
        self,
        action: Any,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        span = self._spans.get(run_id) or (
            self._spans.get(parent_run_id) if parent_run_id else None
        )
        if not span:
            return
        tool = getattr(action, "tool", None)
        tool_input = getattr(action, "tool_input", None)
        if tool:
            span.set_attribute("neatlogs.agent.action.tool", str(tool))
        if tool_input is not None:
            span.set_attribute("neatlogs.agent.action.tool_input", serialize(tool_input)[:5000])
        log = getattr(action, "log", None)
        if log:
            span.set_attribute("neatlogs.agent.action.log", str(log)[:5000])

    async def on_agent_finish(
        self,
        finish: Any,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        span = self._spans.get(run_id) or (
            self._spans.get(parent_run_id) if parent_run_id else None
        )
        if not span:
            return
        return_values = getattr(finish, "return_values", None)
        if return_values:
            span.set_attribute("neatlogs.agent.finish.output", serialize(return_values)[:10000])

    async def on_tool_start(
        self,
        serialized: Dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        tracer = get_tracer()
        serialized = serialized or {}
        name = serialized.get("name", "") or (
            serialized.get("id", [""])[-1] if serialized.get("id") else "tool"
        )

        ctx = self._start_ctx(parent_run_id, run_id, "tool")

        span = tracer.start_span(
            name=f"langchain.tool.{name}",
            context=ctx,
            attributes={
                "neatlogs.span.kind": "tool",
                "neatlogs.tool.name": name,
            },
        )

        if input_str:
            span.set_attribute("input.value", input_str)

        self._spans[run_id] = span
        self._contexts[run_id] = _span_in_ctx(span, ctx)

    async def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        span = self._spans.pop(run_id, None)
        self._contexts.pop(run_id, None)
        if not span:
            return

        if output is not None:
            output_str = str(output) if not isinstance(output, str) else output
            span.set_attribute("output.value", output_str[:10000])

        span.set_status(StatusCode.OK)
        span.end()
        self._end_auto_root(run_id)

    async def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        span = self._spans.pop(run_id, None)
        self._contexts.pop(run_id, None)
        if not span:
            return
        span.set_status(StatusCode.ERROR, str(error))
        span.record_exception(error)
        span.end()
        self._end_auto_root(run_id)


# A LangChain call made inside a traced run can arrive without the run's
# config, for example a model call inside an async node on Python < 3.11, where
# LangChain cannot pass the config into the node. LangChain adds the forwarder
# held here to every call it configures, and the forwarder passes such a call to
# the handler of the run it is inside. Calls the handler already receives, and
# calls outside any live run, are left alone.
_active_forwarder: ContextVar[Optional["_LostConfigForwarder"]] = ContextVar(
    "neatlogs_langchain_lost_config_forwarder", default=None
)
_lost_config_hook_registered = False


def _register_lost_config_hook() -> None:
    global _lost_config_hook_registered
    if _lost_config_hook_registered:
        return
    try:
        from langchain_core.tracers.context import register_configure_hook
    except Exception:
        return
    register_configure_hook(_active_forwarder, inheritable=True)
    _lost_config_hook_registered = True


def current_node_span() -> Optional[Any]:
    """The span of the LangGraph node this code runs in, when the handler traces it."""
    forwarder = _active_forwarder.get()
    if forwarder is None:
        return None
    handler = forwarder._handler
    return next(
        (
            handler._spans[run]
            for run in reversed(handler._active_chains.get())
            if run in handler._spans
        ),
        None,
    )


class _LostConfigForwarder(AsyncCallbackHandler, BaseCallbackHandler):
    run_inline = True

    def __init__(self, handler: "NeatlogsCallbackHandler"):
        super().__init__()
        self._handler = handler
        self._forwarded: set = set()

    def _claim(self, run_id: Any, parent_run_id: Any) -> bool:
        if run_id is None or run_id in self._handler._spans:
            return False
        # A task that outlives its node makes calls of its own, even while the graph still runs.
        # Steps of a call claimed before the node ended still belong to that call.
        if not self._handler._in_live_node() and parent_run_id not in self._forwarded:
            return False
        self._forwarded.add(run_id)
        return True


def _forward(name: str):
    starts = name.endswith("_start")
    finishes = name.endswith("_end") or name.endswith("_error")

    async def forward(self: _LostConfigForwarder, *args: Any, **kwargs: Any) -> Any:
        run_id = kwargs.get("run_id")
        if starts:
            if not self._claim(run_id, kwargs.get("parent_run_id")):
                return None
        elif run_id not in self._forwarded:
            return None
        elif finishes:
            self._forwarded.discard(run_id)
        result = getattr(self._handler, name)(*args, **kwargs)
        return await result if inspect.isawaitable(result) else result

    forward.__name__ = name
    return forward


for _event in [
    name
    for name, value in vars(NeatlogsCallbackHandler).items()
    if name.startswith("on_") and callable(value)
]:
    setattr(_LostConfigForwarder, _event, _forward(_event))
