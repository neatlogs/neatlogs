"""
Decorators for custom orchestration.

This module provides the unified @span decorator for instrumenting custom code.
"""

from __future__ import annotations

import functools
import inspect
import json
import logging
from typing import Any, Callable, Dict, Literal, Optional, TypeVar

from opentelemetry import trace as otel_trace
from opentelemetry.trace import Status, StatusCode

from ..core.code_location import capture_enabled
from ._base import _capture_code_attrs, _decorate_span, _safe_json_dumps

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


def _create_mcp_tool_decorator(
    name: Optional[str] = None,
    *,
    tool_name: Optional[str] = None,
    description: Optional[str] = None,
    tool_json_schema: Optional[dict] = None,
    session_id: Optional[str] = None,
    session_name: Optional[str] = None,
    parent_session_id: Optional[str] = None,
    prompt_version: Optional[str] = None,
    checkpoint_id: Optional[str] = None,
) -> Callable[[F], F]:
    """
    Create MCP tool decorator with EXACT logic from original mcp_tool.py.

    This preserves the exact behavior:
    - Checks args[0] for Pydantic models BEFORE signature binding
    - Wraps string results as {"result": "..."} for output.value
    - Sets both mcp.* and standard attributes explicitly
    """

    def decorator(func: F) -> F:
        from .._wrap_utils import _has_active_recording_parent, neatlogs_span
        from ..core.session import apply_session_attributes

        span_name = name or f"{func.__name__}.tool"
        tool_name_attr = tool_name or func.__name__

        # Capture code-location attrs once at decoration time so that MCP_TOOL
        # spans carry the same ``code.*`` metadata as every other kind.
        code_attrs = _capture_code_attrs(func)

        def _apply_code_attrs(span):
            for k, v in code_attrs.items() if capture_enabled() else ():
                span.set_attribute(k, v)
            if prompt_version:
                span.set_attribute("neatlogs.prompt.version", str(prompt_version))
            if checkpoint_id:
                span.set_attribute("neatlogs.checkpoint.id", str(checkpoint_id)[:200])

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                is_root = not _has_active_recording_parent()
                with neatlogs_span(
                    __name__,
                    span_name,
                    kind=otel_trace.SpanKind.INTERNAL,
                ) as span:
                    span.set_attribute("mcp.tool.name", tool_name_attr)
                    span.set_attribute("openinference.span.kind", "MCP_TOOL")
                    span.set_attribute("tool.name", tool_name_attr)
                    _apply_code_attrs(span)
                    apply_session_attributes(
                        span,
                        session_id,
                        is_root=is_root,
                        session_name=session_name,
                        parent_session_id=parent_session_id,
                    )

                    if description:
                        span.set_attribute("tool.description", description)
                    if tool_json_schema is not None:
                        span.set_attribute("tool.json_schema", json.dumps(tool_json_schema))

                    try:
                        # EXACT original logic: check args[0] first
                        if args and hasattr(args[0], "model_dump"):
                            arguments = args[0].model_dump()
                        else:
                            sig = inspect.signature(func)
                            bound = sig.bind_partial(*args, **kwargs)
                            bound.apply_defaults()
                            arguments = dict(bound.arguments)

                        span.set_attribute("mcp.tool.arguments", json.dumps(arguments))
                        span.set_attribute("tool.parameters", json.dumps(arguments))
                        span.set_attribute("input.value", json.dumps(arguments))
                        span.set_attribute("input.mime_type", "application/json")
                    except Exception as e:
                        logger.debug(f"Failed to set MCP tool input attributes: {e}")

                    try:
                        result = await func(*args, **kwargs)
                        try:
                            # EXACT original logic: wrap strings, set both attributes
                            if isinstance(result, dict):
                                span.set_attribute("mcp.response.value", json.dumps(result))
                                span.set_attribute("output.value", json.dumps(result))
                                span.set_attribute("output.mime_type", "application/json")
                            elif isinstance(result, str):
                                output = {"result": result}
                                span.set_attribute("mcp.response.value", json.dumps(output))
                                span.set_attribute("output.value", json.dumps(output))
                                span.set_attribute("output.mime_type", "application/json")
                        except Exception as e:
                            logger.debug(f"Failed to set MCP tool output attributes: {e}")

                        span.set_status(Status(StatusCode.OK))
                        return result

                    except Exception as e:
                        span.record_exception(e)
                        span.set_status(Status(StatusCode.ERROR, str(e)))
                        raise

            return async_wrapper

        else:

            @functools.wraps(func)
            def sync_wrapper(*args, **kwargs):
                is_root = not _has_active_recording_parent()
                with neatlogs_span(
                    __name__,
                    span_name,
                    kind=otel_trace.SpanKind.INTERNAL,
                ) as span:
                    span.set_attribute("mcp.tool.name", tool_name_attr)
                    span.set_attribute("openinference.span.kind", "MCP_TOOL")
                    span.set_attribute("tool.name", tool_name_attr)
                    _apply_code_attrs(span)
                    apply_session_attributes(
                        span,
                        session_id,
                        is_root=is_root,
                        session_name=session_name,
                        parent_session_id=parent_session_id,
                    )

                    if description:
                        span.set_attribute("tool.description", description)
                    if tool_json_schema is not None:
                        span.set_attribute("tool.json_schema", json.dumps(tool_json_schema))

                    try:
                        # EXACT original logic: check args[0] first
                        if args and hasattr(args[0], "model_dump"):
                            arguments = args[0].model_dump()
                        else:
                            sig = inspect.signature(func)
                            bound = sig.bind_partial(*args, **kwargs)
                            bound.apply_defaults()
                            arguments = dict(bound.arguments)

                        span.set_attribute("mcp.tool.arguments", json.dumps(arguments))
                        span.set_attribute("tool.parameters", json.dumps(arguments))
                        span.set_attribute("input.value", json.dumps(arguments))
                        span.set_attribute("input.mime_type", "application/json")
                    except Exception as e:
                        logger.debug(f"Failed to set MCP tool input attributes: {e}")

                    try:
                        result = func(*args, **kwargs)
                        try:
                            # EXACT original logic: wrap strings, set both attributes
                            if isinstance(result, dict):
                                span.set_attribute("mcp.response.value", json.dumps(result))
                                span.set_attribute("output.value", json.dumps(result))
                                span.set_attribute("output.mime_type", "application/json")
                            elif isinstance(result, str):
                                output = {"result": result}
                                span.set_attribute("mcp.response.value", json.dumps(output))
                                span.set_attribute("output.value", json.dumps(output))
                                span.set_attribute("output.mime_type", "application/json")
                        except Exception as e:
                            logger.debug(f"Failed to set MCP tool output attributes: {e}")

                        span.set_status(Status(StatusCode.OK))
                        return result

                    except Exception as e:
                        span.record_exception(e)
                        span.set_status(Status(StatusCode.ERROR, str(e)))
                        raise

            return sync_wrapper

    return decorator


def span(
    kind: str,
    name: Optional[str] = None,
    *,
    # Common attributes
    description: Optional[str] = None,
    version: Optional[str] = None,
    tags: Optional[list[str]] = None,
    capture_input: Optional[bool] = None,
    capture_output: Optional[bool] = None,
    input_mapper: Optional[Callable] = None,
    output_mapper: Optional[Callable] = None,
    capture_stdout: bool = False,
    mask: Optional[Callable] = None,
    # Agent-specific
    role: Optional[str] = None,
    goal: Optional[str] = None,
    # Tool-specific
    tool_name: Optional[str] = None,
    parameters: Optional[Dict[str, Any]] = None,
    replay: bool | Literal["awaitable"] = False,
    # Session grouping (groups the traces of a conversation; set on the WORKFLOW root)
    session_id: Optional[str] = None,
    session_name: Optional[str] = None,
    parent_session_id: Optional[str] = None,
    # End-user identity (one end-user per trace; usually set on the WORKFLOW root)
    end_user_id: Optional[str] = None,
    end_user_metadata: Optional[Dict[str, Any]] = None,
    # Backtracking & provenance metadata
    prompt_version: Optional[str] = None,
    checkpoint_id: Optional[str] = None,
) -> Callable[[F], F]:
    """
    Universal decorator for instrumenting custom code with observability spans.

    This is the single, unified decorator that replaces @workflow, @agent, @chain, etc.
    Specify the span type using the `kind` parameter.

    Args:
        kind: OpenInference span kind - one of:
              "WORKFLOW" - Top-level orchestration entry point
              "AGENT" - Agent execution with optional role/goal
              "CHAIN" - Generic sequential steps/processing
              "TOOL" - Tool or function call
              "RETRIEVER" - RAG retrieval operation
              "EMBEDDING" - Embedding generation
              "MCP_TOOL" - MCP protocol tool call
        name: Optional span name (defaults to function name)
        description: Human-readable description
        version: Version identifier for tracking changes
        tags: List of tags for filtering/grouping
        capture_input: Whether to capture function input (default: True)
        capture_output: Whether to capture function output (default: True)
        input_mapper: Project bound arguments before input capture.
        output_mapper: Project the result (or collected stream chunks) before output capture.
              Mappers affect captured I/O only; failures omit the field and preserve execution.

        # Agent-specific parameters (when kind="AGENT"):
        role: Agent role description (also sets agent.name)
        goal: Agent goal/objective

        # Tool-specific parameters (when kind="TOOL" or kind="MCP_TOOL"):
        tool_name: Tool identifier
        parameters: Tool parameter schema
        replay: Opt in to JSON tool replay. "awaitable" requires an async def tool;
              synchronous factories returning Tasks/coroutines cannot be captured losslessly.

        # Session grouping (typically only on the WORKFLOW root):
        session_id: Session identifier for grouping multi-turn traces.
        session_name: Optional human-readable session title (sanitized, root-only).
        parent_session_id: Optional parent session identifier for child/subagent sessions (root-only).

        # End-user identity (typically only on the WORKFLOW root):
        end_user_id: Identifier of the END-USER this trace belongs to — the user
              of your application, not the operator running the SDK. One end-user
              per trace; the backend rolls it up to the trace + session for
              filtering/analytics. Distinct from init(user_id=...).
        end_user_metadata: Optional dict of arbitrary end-user fields, stored as
              JSON on the trace (e.g. {"plan": "pro"}).

        Note: MCP_TOOL automatically handles:

    Returns:
        Decorated function with span instrumentation

    Examples:
        Top-level workflow:

        >>> @span(kind="WORKFLOW", name="support_workflow")
        >>> def handle_support(query: str):
        ...     docs = retrieve_docs(query)
        ...     return generate_answer(docs)

        Agent with role:

        >>> @span(kind="AGENT", role="Researcher", goal="Find relevant papers")
        >>> def research_agent(topic: str):
        ...     return search_and_analyze(topic)

        Generic processing step:

        >>> @span(kind="CHAIN", name="data_preprocessing")
        >>> def preprocess(data):
        ...     cleaned = clean(data)
        ...     return validate(cleaned)

        Tool/function call:

        >>> @span(kind="TOOL", tool_name="web_search")
        >>> def search_web(query: str):
        ...     return requests.get(f"https://api.search.com?q={query}")

        Retrieval operation:

        >>> @span(kind="RETRIEVER", name="vector_search")
        >>> def retrieve_docs(query: str):
        ...     return vector_db.search(query)

        MCP tool with auto Pydantic handling:

        >>> @span(kind="MCP_TOOL", tool_name="add_numbers", description="Add two numbers")
        >>> async def add(a: int, b: int) -> str:
        ...     return f"Result: {a + b}"

    Note:
        This decorator is for instrumenting YOUR custom code. Framework code
        (LangChain, LlamaIndex, OpenAI, etc) is auto-instrumented and doesn't
        need decoration.
    """
    # Validate kind
    valid_kinds = {
        "WORKFLOW",
        "AGENT",
        "CHAIN",
        "TOOL",
        "RETRIEVER",
        "RERANKER",
        "VECTOR_STORE",
        "EMBEDDING",
        "GUARDRAIL",
        "EVALUATOR",
        "MEMORY",
        "MCP_TOOL",
    }
    replayable_kinds = {
        "TOOL",
        "MCP_TOOL",
        "RETRIEVER",
        "RERANKER",
        "VECTOR_STORE",
        "MEMORY",
        "GUARDRAIL",
    }
    kind_upper = kind.upper()
    if kind_upper not in valid_kinds:
        raise ValueError(f"Invalid span kind: {kind}. Must be one of {valid_kinds}")

    if replay is not False and kind_upper not in replayable_kinds:
        raise ValueError(
            "Replay is supported only for TOOL, MCP_TOOL, RETRIEVER, RERANKER, "
            "VECTOR_STORE, MEMORY, and GUARDRAIL spans"
        )

    # MCP_TOOL requires special handling to match exact original logic
    # (needs access to raw args[0] before binding, special output wrapping)
    if kind_upper == "MCP_TOOL":
        decorate = _create_mcp_tool_decorator(
            name=name,
            tool_name=tool_name,
            description=description,
            session_id=session_id,
            session_name=session_name,
            parent_session_id=parent_session_id,
            prompt_version=prompt_version,
            checkpoint_id=checkpoint_id,
        )
        if replay is False:
            return decorate

        def replay_mcp(func):
            from ..replay.contracts import ReplayError
            from ..replay.tools import replay_tool

            if replay == "awaitable" and not inspect.iscoroutinefunction(func):
                raise ReplayError("Use async def for captured awaitable tool replay.")
            return decorate(
                replay_tool(func, name=tool_name or func.__name__, result=replay, kind="tool")
            )

        return replay_mcp

    # Build attributes based on kind
    extra: Dict[str, Any] = {}
    if prompt_version:
        extra["neatlogs.prompt.version"] = str(prompt_version)
    if checkpoint_id:
        extra["neatlogs.checkpoint.id"] = str(checkpoint_id)[:200]

    # Agent-specific attributes
    if kind_upper == "AGENT":
        if role:
            extra["agent.name"] = role
            extra["neatlogs.agent.role"] = role
        if goal:
            extra["neatlogs.agent.goal"] = goal

    # Tool-specific attributes
    elif kind_upper == "TOOL":
        if tool_name:
            extra["tool.name"] = tool_name
        if description:
            extra["tool.description"] = description
        if parameters is not None:
            extra["tool.parameters"] = _safe_json_dumps(parameters)

    # Use specialized postprocessor for retriever
    postprocess_result = None
    if kind_upper == "RETRIEVER":
        postprocess_result = _retriever_postprocessor

    decorate = _decorate_span(
        openinference_kind=kind_upper,
        name=name,
        description=description if kind_upper not in ("TOOL", "MCP_TOOL") else None,
        version=version,
        tags=tags,
        attributes=extra,
        capture_input=capture_input,
        capture_output=capture_output,
        input_mapper=input_mapper,
        output_mapper=output_mapper,
        capture_stdout=capture_stdout,
        postprocess_result=postprocess_result,
        mask=mask,
        # Session/end-user belong to the trace root only. _decorate_span stamps
        # these at call time, and only when the decorated span is a root (no
        # active parent). The backend rolls the value up to group session traces.
        session_id=session_id,
        session_name=session_name,
        parent_session_id=parent_session_id,
        end_user_id=end_user_id,
        end_user_metadata=end_user_metadata,
    )
    if replay is False:
        return decorate

    def replay_decorator(func):
        from ..replay.contracts import ReplayError
        from ..replay.tools import replay_tool

        if replay == "awaitable" and not inspect.iscoroutinefunction(func):
            raise ReplayError("Use async def for captured awaitable tool replay.")
        # Export the same default identity used by replay lookup.
        if kind_upper == "TOOL" and not tool_name:
            extra["tool.name"] = name or func.__name__
        replay_kind = "tool" if kind_upper == "TOOL" else kind_upper.lower()
        return decorate(
            replay_tool(
                func,
                name=tool_name or name or func.__name__,
                result=replay,
                kind=replay_kind,
            )
        )

    return replay_decorator


def _retriever_postprocessor(span: Any, result: Any, bound_inputs: Dict[str, Any]) -> None:
    """Helper to set canonical retriever-specific attributes."""
    # Extract query
    query = None
    for k in ("query", "question", "text"):
        v = bound_inputs.get(k)
        if isinstance(v, str) and v:
            query = v
            break
    if query is None:
        for v in bound_inputs.values():
            if isinstance(v, str) and v:
                query = v
                break
    if query:
        span.set_attribute("neatlogs.retriever.query", query)

    # Extract documents
    docs: Any = None
    if (
        isinstance(result, tuple)
        and len(result) == 2
        and isinstance(result[0], list)
        and isinstance(result[1], dict)
    ):
        result = result[0]
    if isinstance(result, (list, tuple)):
        docs = list(result)
    elif isinstance(result, dict):
        for key in ("documents", "docs", "results", "matches", "items", "data"):
            v = result.get(key)
            if isinstance(v, (list, tuple)):
                docs = list(v)
                break
    if not docs:
        return

    # Set document attributes
    for i, doc in enumerate(docs):
        score = None
        if isinstance(doc, tuple) and len(doc) == 2:
            doc, score = doc
        if hasattr(doc, "page_content"):
            doc = {
                "id": getattr(doc, "id", None),
                "content": doc.page_content,
                "metadata": getattr(doc, "metadata", {}),
                "score": score,
            }
        if isinstance(doc, str):
            span.set_attribute(f"neatlogs.retriever.documents.{i}.content", doc)
            continue

        if isinstance(doc, dict):
            doc_id = doc.get("id") or doc.get("_id") or doc.get("doc_id")
            content = doc.get("content") or doc.get("document") or doc.get("text")
            score = next(
                (doc[key] for key in ("score", "_score", "distance") if doc.get(key) is not None),
                score,
            )
            metadata = (
                dict(doc.get("metadata") or {}) if isinstance(doc.get("metadata"), dict) else {}
            )
            for freshness_key in ("updated_at", "created_at", "timestamp", "last_modified"):
                if doc.get(freshness_key) is not None and freshness_key not in metadata:
                    metadata[freshness_key] = doc[freshness_key]

            if doc_id is not None:
                span.set_attribute(f"neatlogs.retriever.documents.{i}.id", str(doc_id))
            if content is not None:
                span.set_attribute(f"neatlogs.retriever.documents.{i}.content", str(content))
            if score is not None:
                try:
                    span.set_attribute(f"neatlogs.retriever.documents.{i}.score", float(score))
                except Exception:
                    span.set_attribute(f"neatlogs.retriever.documents.{i}.score", str(score))
            if metadata:
                span.set_attribute(
                    f"neatlogs.retriever.documents.{i}.metadata",
                    _safe_json_dumps(metadata),
                )
