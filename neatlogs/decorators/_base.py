"""
Decorator primitives for Neatlogs custom orchestration spans.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
from typing import Any, Callable, Dict, Optional, Tuple, TypeVar, Union

from opentelemetry import trace as otel_trace
from opentelemetry.trace import Status, StatusCode

from ..core.code_location import capture_enabled, register_user_source, source_file_attributes

F = TypeVar("F", bound=Callable[..., Any])
_MAX_SEMANTIC_STREAM_EVENTS = 128


def _capture_code_attrs(func: Callable[..., Any]) -> Dict[str, Any]:
    """
    Capture static code-location attributes for a decorated function.

    Uses ``inspect.unwrap(func)`` so that when ``@neatlogs.span`` is stacked on
    top of other decorators (e.g. ``@retry``) that correctly set ``__wrapped__``
    via ``functools.wraps``, the reported file / line / qualname point at the
    user's source rather than at the inner decorator module.

    All lookups are best-effort; built-ins and C-extension callables raise
    ``TypeError`` / ``OSError`` and are silently skipped.
    """
    try:
        target = inspect.unwrap(func)
    except ValueError:
        # Cycle in the __wrapped__ chain — fall back to the outer callable.
        target = func

    attrs: Dict[str, Any] = {}
    try:
        source_file = inspect.getfile(target)
        register_user_source(source_file)
        attrs.update(source_file_attributes(source_file))
    except (TypeError, OSError):
        pass
    attrs["code.function.name"] = getattr(target, "__qualname__", target.__name__)
    try:
        _, lineno = inspect.getsourcelines(target)
        attrs["code.line.number"] = lineno
    except (TypeError, OSError):
        pass
    module = getattr(target, "__module__", None)
    if module:
        attrs["code.namespace"] = module
    return attrs


def _serialize_obj(obj: Any) -> Any:
    """
    Convert complex objects to JSON-serializable dicts.
    Handles common Python library objects (Pydantic, dataclasses, ORM models, etc.)
    """
    # Handle None, primitives
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj

    # Handle lists and tuples
    if isinstance(obj, (list, tuple)):
        return [_serialize_obj(item) for item in obj]

    # Handle dicts
    if isinstance(obj, dict):
        return {k: _serialize_obj(v) for k, v in obj.items()}

    # Try common serialization methods (Pydantic, dataclasses, etc.)
    for method in ["model_dump", "dict", "to_dict", "to_json", "as_dict"]:
        if hasattr(obj, method):
            try:
                result = getattr(obj, method)()
                # to_json returns string, need to parse it
                if method == "to_json" and isinstance(result, str):
                    return json.loads(result)
                return _serialize_obj(result) if isinstance(result, dict) else result
            except Exception:
                continue

    # Try extracting __dict__ (works for many custom classes)
    if hasattr(obj, "__dict__"):
        try:
            # Filter out private attributes and methods
            obj_dict = {
                k: _serialize_obj(v)
                for k, v in obj.__dict__.items()
                if not k.startswith("_") and not callable(v)
            }
            if obj_dict:  # Only return if we got some data
                return obj_dict
        except Exception:
            pass

    # Last resort: convert to string. Guard against objects whose
    # __str__/__repr__ raises — telemetry capture must never crash the
    # application it is observing.
    try:
        return str(obj)
    except Exception:
        return f"<unserializable {type(obj).__name__}>"


def _sanitize_non_finite(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Infinity/-Infinity) with a
    string form so the serialized output is valid JSON. These tokens are not
    valid JSON per RFC 8259 and are rejected by strict parsers such as
    JavaScript's JSON.parse."""
    if isinstance(obj, float):
        if obj != obj:  # NaN
            return "NaN"
        if obj == float("inf"):
            return "Infinity"
        if obj == float("-inf"):
            return "-Infinity"
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_non_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_non_finite(v) for v in obj]
    return obj


_REPLAYABLE_SPAN_KINDS = frozenset(
    {"TOOL", "MCP_TOOL", "RETRIEVER", "RERANKER", "VECTOR_STORE", "MEMORY", "GUARDRAIL"}
)


def _safe_json_dumps(value: Any, *, span=None) -> str:
    if (
        span is not None
        and (getattr(span, "attributes", None) or {}).get("openinference.span.kind")
        in _REPLAYABLE_SPAN_KINDS
    ):
        from ..replay.contracts import ReplayError, json_value

        try:
            json_value(value)
        except ReplayError:
            span.set_attribute("neatlogs.capture_fidelity", "lossy")
    try:
        # Use custom serializer that handles complex objects.
        # allow_nan=False keeps output RFC 8259-compliant: bare NaN/Infinity/
        # -Infinity are not valid JSON and are rejected by strict parsers such
        # as JavaScript's JSON.parse. This matches doctor_v2's json.dumps usage.
        serialized = _serialize_obj(value)
        try:
            return json.dumps(serialized, allow_nan=False)
        except ValueError:
            # Non-finite float present: sanitize to string tokens so the data
            # is still captured (not lost) and the result stays valid JSON.
            return json.dumps(_sanitize_non_finite(serialized), allow_nan=False)
    except Exception:
        # Final fallback: convert entire value to string. str() can itself
        # raise (a broken __str__/__repr__), so guard it too — this function
        # must never propagate an exception into the traced application.
        try:
            return json.dumps(str(value))
        except Exception:
            return json.dumps(f"<unserializable {type(value).__name__}>")


def _bind_call_args(
    func: Callable[..., Any], args: Tuple[Any, ...], kwargs: Dict[str, Any]
) -> Dict[str, Any]:
    try:
        sig = inspect.signature(func)
        bound = sig.bind_partial(*args, **kwargs)
        bound.apply_defaults()
        arguments = dict(bound.arguments)
        first_parameter = next(iter(sig.parameters), None)
        if first_parameter in ("self", "cls") and first_parameter in arguments:
            receiver = arguments[first_parameter]
            owner = receiver if inspect.isclass(receiver) else type(receiver)
            descriptor = inspect.getattr_static(owner, func.__name__, None)
            if isinstance(descriptor, classmethod):
                descriptor = descriptor.__func__
            if not isinstance(descriptor, staticmethod) and callable(descriptor):
                if inspect.unwrap(descriptor) is inspect.unwrap(func):
                    arguments.pop(first_parameter, None)
        return arguments
    except Exception:
        return {"args": list(args), "kwargs": kwargs}


def _set_common_span_attrs(
    span,
    *,
    openinference_kind: str,
    name: str,
    version: Optional[str] = None,
    tags: Optional[list[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    attributes: Optional[Dict[str, Any]] = None,
) -> None:
    span.set_attribute("neatlogs.internal", True)

    span.set_attribute("openinference.span.kind", openinference_kind)

    # Set neatlogs.span.kind for simplified view
    span.set_attribute("neatlogs.span.kind", openinference_kind.lower())

    if tags:
        span.set_attribute("tag.tags", tags)
    if metadata:
        span.set_attribute("metadata", _safe_json_dumps(metadata))

    if version:
        span.set_attribute("neatlogs.version", version)

    if attributes:
        for k, v in attributes.items():
            if v is None:
                continue
            try:
                span.set_attribute(k, v)
            except Exception:
                span.set_attribute(k, str(v))


def _capture_io(span, field: str, value: Any, mapper: Optional[Callable] = None) -> None:
    try:
        projected = mapper(value) if mapper is not None else value
        span.set_attribute(
            f"{field}.value", _safe_json_dumps(projected, span=span if field == "output" else None)
        )
        span.set_attribute(f"{field}.mime_type", "application/json")
    except Exception:
        try:
            span.add_event("neatlogs.capture.error", {"field": field})
        except Exception:
            pass


def _decorate_span(
    *,
    openinference_kind: str,
    name: Optional[str] = None,
    description: Optional[str] = None,
    version: Optional[str] = None,
    tags: Optional[list[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    attributes: Optional[Dict[str, Any]] = None,
    capture_input: Optional[bool] = None,
    capture_output: Optional[bool] = None,
    input_mapper: Optional[Callable] = None,
    output_mapper: Optional[Callable] = None,
    capture_stdout: bool = False,
    postprocess_result: Optional[Callable[[Any, Any, Dict[str, Any]], None]] = None,
    mask: Optional[Callable] = None,
    session_id: Optional[str] = None,
    end_user_id: Optional[str] = None,
    end_user_metadata: Optional[Dict[str, Any]] = None,
) -> Callable[[F], F]:
    """
    Generic decorator factory for a single span boundary.
    """

    def _is_root_span() -> bool:
        """True when no recording NEATLOGS span is currently active — i.e. the span
        this decorator creates will be the trace root. A foreign span (a user's own
        OTel/Langfuse tracer active in-process) does NOT count as a parent."""
        from .._wrap_utils import _has_active_recording_parent

        return not _has_active_recording_parent()

    def decorator(func: F) -> F:
        from .._wrap_utils import neatlogs_span

        span_name = name or func.__name__

        # Full-fidelity capture is the SDK default. Privacy-sensitive callers
        # can disable either side explicitly on this decorator, while the
        # exporter-level mask remains the global privacy boundary. A process
        # environment switch cannot truthfully protect provider wrappers that
        # do not consult it, so decorators must not pretend otherwise.
        cap_in = True if capture_input is None else capture_input
        cap_out = True if capture_output is None else capture_output

        # Capture code location once at decoration time — these are static
        # properties of the decorated function so there is no per-call overhead.
        # Caller-supplied ``attributes`` intentionally win on key collision so
        # that users can override auto-captured values if needed.
        code_attrs = _capture_code_attrs(func)
        merged_attrs = {**code_attrs, **(attributes or {})}

        def _span_attrs() -> Dict[str, Any]:
            return merged_attrs if capture_enabled() else (attributes or {})

        def _initialize_auto_root(root: Any) -> None:
            from ..core.end_user import apply_end_user_attributes
            from ..core.session import apply_session_attributes

            apply_session_attributes(root, session_id, is_root=True)
            apply_end_user_attributes(root, end_user_id, end_user_metadata, is_root=True)

        def _prepare_stream_span(span, args, kwargs, *, is_root: bool):
            from ..core.end_user import apply_end_user_attributes
            from ..core.mask import register_mask
            from ..core.session import apply_session_attributes

            _set_common_span_attrs(
                span,
                openinference_kind=openinference_kind,
                name=span_name,
                version=version,
                tags=tags,
                metadata=metadata,
                attributes=_span_attrs(),
            )
            apply_session_attributes(span, session_id, is_root=is_root)
            apply_end_user_attributes(span, end_user_id, end_user_metadata, is_root=is_root)
            if mask is not None:
                span.set_attribute("neatlogs.mask_id", register_mask(mask))
            if description:
                span.set_attribute("neatlogs.description", description)
            bound = _bind_call_args(func, args, kwargs)
            if cap_in:
                _capture_io(span, "input", bound, input_mapper)
            return bound

        def _record_stream_chunk(span, index: int, value: Any) -> None:
            if index >= _MAX_SEMANTIC_STREAM_EVENTS:
                return
            serialized = _safe_json_dumps(value)
            summary: Dict[str, Any] = {
                "value_type": type(value).__name__,
                "encoded_bytes": len(serialized.encode("utf-8")),
            }
            if isinstance(value, dict):
                summary["keys"] = sorted(str(key) for key in value.keys())
            elif isinstance(value, (list, tuple)):
                summary["items"] = len(value)
            span.add_event(
                "neatlogs.stream.chunk",
                {
                    "neatlogs.stream.chunk.index": index,
                    "neatlogs.stream.chunk.summary": _safe_json_dumps(summary),
                },
            )

        def _set_stream_counts(span, count: int) -> None:
            span.set_attribute("neatlogs.stream.chunk_count", count)
            if count > _MAX_SEMANTIC_STREAM_EVENTS:
                span.set_attribute(
                    "neatlogs.stream.events_dropped",
                    count - _MAX_SEMANTIC_STREAM_EVENTS,
                )

        def _finish_stream(span, chunks: list[Any], bound_inputs: Dict[str, Any]) -> None:
            _set_stream_counts(span, len(chunks))
            if postprocess_result is not None:
                try:
                    postprocess_result(span, chunks, bound_inputs)
                except Exception:
                    pass
            if cap_out:
                _capture_io(span, "output", chunks, output_mapper)
            span.set_status(Status(StatusCode.OK))

        if inspect.isasyncgenfunction(func):

            @functools.wraps(func)
            async def async_generator_wrapper(*args: Any, **kwargs: Any):
                from ..core.capture import BoundedTextAccumulator
                from ..core.log import _CaptureStdoutContext

                is_root = _is_root_span()
                span_context = neatlogs_span(
                    __name__,
                    span_name,
                    kind=otel_trace.SpanKind.INTERNAL,
                    _auto_root_kind=openinference_kind,
                    _auto_root_initializer=_initialize_auto_root,
                )
                with span_context as span:
                    bound_inputs = _prepare_stream_span(
                        span,
                        args,
                        kwargs,
                        is_root=is_root and not span_context.has_auto_root,
                    )
                    chunks: list[Any] = []
                    stream_output = BoundedTextAccumulator()
                    stdout_ctx = _CaptureStdoutContext() if capture_stdout else None
                    if stdout_ctx:
                        stdout_ctx.__enter__()
                    iterator = func(*args, **kwargs)
                    try:
                        async for chunk in iterator:
                            chunks.append(chunk)
                            if output_mapper is None:
                                _record_stream_chunk(span, len(chunks) - 1, chunk)
                            _set_stream_counts(span, len(chunks))
                            if cap_out and output_mapper is None:
                                # Incremental, bounded: re-serializing the whole chunk list on
                                # every chunk is O(n^2); the accumulator keeps a bounded prefix
                                # plus a running digest, so partial output survives shutdown
                                # without the quadratic cost.
                                stream_output.append(
                                    ("[" if len(chunks) == 1 else ",") + _safe_json_dumps(chunk)
                                )
                                span.set_attribute(
                                    "output.value",
                                    stream_output.value()
                                    + ("" if stream_output.truncated else "]"),
                                )
                                span.set_attribute("output.mime_type", "application/json")
                            yield chunk
                        _finish_stream(span, chunks, bound_inputs)
                    except (GeneratorExit, asyncio.CancelledError):
                        span.set_attribute("neatlogs.stream.cancelled", True)
                        _set_stream_counts(span, len(chunks))
                        if cap_out:
                            _capture_io(span, "output", chunks, output_mapper)
                        raise
                    except Exception as exc:
                        _set_stream_counts(span, len(chunks))
                        if cap_out:
                            _capture_io(span, "output", chunks, output_mapper)
                        span.record_exception(exc)
                        span.set_status(Status(StatusCode.ERROR, str(exc)))
                        raise
                    finally:
                        try:
                            await iterator.aclose()
                        finally:
                            if stdout_ctx:
                                stdout_ctx.__exit__(None, None, None)

            return async_generator_wrapper

        if inspect.isgeneratorfunction(func):

            @functools.wraps(func)
            def generator_wrapper(*args: Any, **kwargs: Any):
                from ..core.capture import BoundedTextAccumulator
                from ..core.log import _CaptureStdoutContext

                is_root = _is_root_span()
                span_context = neatlogs_span(
                    __name__,
                    span_name,
                    kind=otel_trace.SpanKind.INTERNAL,
                    _auto_root_kind=openinference_kind,
                    _auto_root_initializer=_initialize_auto_root,
                )
                with span_context as span:
                    bound_inputs = _prepare_stream_span(
                        span,
                        args,
                        kwargs,
                        is_root=is_root and not span_context.has_auto_root,
                    )
                    chunks: list[Any] = []
                    stream_output = BoundedTextAccumulator()
                    stdout_ctx = _CaptureStdoutContext() if capture_stdout else None
                    if stdout_ctx:
                        stdout_ctx.__enter__()
                    try:
                        for chunk in func(*args, **kwargs):
                            chunks.append(chunk)
                            if output_mapper is None:
                                _record_stream_chunk(span, len(chunks) - 1, chunk)
                            _set_stream_counts(span, len(chunks))
                            if cap_out and output_mapper is None:
                                # Incremental, bounded: re-serializing the whole chunk list on
                                # every chunk is O(n^2); the accumulator keeps a bounded prefix
                                # plus a running digest, so partial output survives shutdown
                                # without the quadratic cost.
                                stream_output.append(
                                    ("[" if len(chunks) == 1 else ",") + _safe_json_dumps(chunk)
                                )
                                span.set_attribute(
                                    "output.value",
                                    stream_output.value()
                                    + ("" if stream_output.truncated else "]"),
                                )
                                span.set_attribute("output.mime_type", "application/json")
                            yield chunk
                        _finish_stream(span, chunks, bound_inputs)
                    except GeneratorExit:
                        span.set_attribute("neatlogs.stream.cancelled", True)
                        _set_stream_counts(span, len(chunks))
                        if cap_out:
                            _capture_io(span, "output", chunks, output_mapper)
                        raise
                    except Exception as exc:
                        _set_stream_counts(span, len(chunks))
                        if cap_out:
                            _capture_io(span, "output", chunks, output_mapper)
                        span.record_exception(exc)
                        span.set_status(Status(StatusCode.ERROR, str(exc)))
                        raise
                    finally:
                        if stdout_ctx:
                            stdout_ctx.__exit__(None, None, None)

            return generator_wrapper

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                from ..core.end_user import apply_end_user_attributes
                from ..core.log import _CaptureStdoutContext
                from ..core.mask import register_mask
                from ..core.session import apply_session_attributes

                is_root = _is_root_span()
                span_context = neatlogs_span(
                    __name__,
                    span_name,
                    kind=otel_trace.SpanKind.INTERNAL,
                    _auto_root_kind=openinference_kind,
                    _auto_root_initializer=_initialize_auto_root,
                )
                with span_context as span:
                    _set_common_span_attrs(
                        span,
                        openinference_kind=openinference_kind,
                        name=span_name,
                        version=version,
                        tags=tags,
                        metadata=metadata,
                        attributes=_span_attrs(),
                    )
                    # Session/end-user belong to the trace root only.
                    span_is_root = is_root and not span_context.has_auto_root
                    apply_session_attributes(span, session_id, is_root=span_is_root)
                    apply_end_user_attributes(
                        span,
                        end_user_id,
                        end_user_metadata,
                        is_root=span_is_root,
                    )
                    if mask is not None:
                        span.set_attribute("neatlogs.mask_id", register_mask(mask))
                    if description:
                        span.set_attribute("neatlogs.description", description)

                    bound_inputs: Optional[Dict[str, Any]] = None
                    if cap_in or postprocess_result is not None:
                        bound_inputs = _bind_call_args(func, args, kwargs)
                    if cap_in and bound_inputs is not None:
                        _capture_io(span, "input", bound_inputs, input_mapper)

                    try:
                        stdout_ctx = _CaptureStdoutContext() if capture_stdout else None
                        if stdout_ctx:
                            stdout_ctx.__enter__()
                        try:
                            result = await func(*args, **kwargs)
                        finally:
                            if stdout_ctx:
                                stdout_ctx.__exit__(None, None, None)

                        if postprocess_result is not None:
                            try:
                                postprocess_result(span, result, bound_inputs or {})
                            except Exception:
                                pass
                        if cap_out:
                            _capture_io(span, "output", result, output_mapper)
                        span.set_status(Status(StatusCode.OK))
                        return result
                    except asyncio.CancelledError:
                        span.set_attribute("neatlogs.stream.cancelled", True)
                        span.set_status(Status(StatusCode.UNSET))
                        raise
                    except Exception as e:
                        span.record_exception(e)
                        span.set_status(Status(StatusCode.ERROR, str(e)))
                        raise

            return async_wrapper

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            from ..core.end_user import apply_end_user_attributes
            from ..core.log import _CaptureStdoutContext
            from ..core.mask import register_mask
            from ..core.session import apply_session_attributes

            is_root = _is_root_span()
            span_context = neatlogs_span(
                __name__,
                span_name,
                kind=otel_trace.SpanKind.INTERNAL,
                _auto_root_kind=openinference_kind,
                _auto_root_initializer=_initialize_auto_root,
            )
            with span_context as span:
                _set_common_span_attrs(
                    span,
                    openinference_kind=openinference_kind,
                    name=span_name,
                    version=version,
                    tags=tags,
                    metadata=metadata,
                    attributes=_span_attrs(),
                )
                # Session/end-user belong to the trace root only.
                span_is_root = is_root and not span_context.has_auto_root
                apply_session_attributes(span, session_id, is_root=span_is_root)
                apply_end_user_attributes(
                    span,
                    end_user_id,
                    end_user_metadata,
                    is_root=span_is_root,
                )
                if mask is not None:
                    span.set_attribute("neatlogs.mask_id", register_mask(mask))
                if description:
                    span.set_attribute("neatlogs.description", description)

                bound_inputs: Optional[Dict[str, Any]] = None
                if cap_in or postprocess_result is not None:
                    bound_inputs = _bind_call_args(func, args, kwargs)
                if cap_in and bound_inputs is not None:
                    _capture_io(span, "input", bound_inputs, input_mapper)

                try:
                    stdout_ctx = _CaptureStdoutContext() if capture_stdout else None
                    if stdout_ctx:
                        stdout_ctx.__enter__()
                    try:
                        result = func(*args, **kwargs)
                    finally:
                        if stdout_ctx:
                            stdout_ctx.__exit__(None, None, None)

                    if postprocess_result is not None:
                        try:
                            postprocess_result(span, result, bound_inputs or {})
                        except Exception:
                            pass
                    if cap_out:
                        _capture_io(span, "output", result, output_mapper)
                    span.set_status(Status(StatusCode.OK))
                    return result
                except Exception as e:
                    span.record_exception(e)
                    span.set_status(Status(StatusCode.ERROR, str(e)))
                    raise

        return sync_wrapper

    return decorator
