"""
Neatlogs span processor — attribute normalization and file logging.
Transport is handled by BatchSpanProcessor + OTLPSpanExporter (added in init.py).
"""

import json
import os
import threading
import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import unquote

from opentelemetry import context as context_api
from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor
from opentelemetry.trace import SpanKind

from .attribute_processor import UnifiedAttributeProcessor
from .backtracking import StepSequenceTracker, apply_provenance_attributes
from .code_location import capture_enabled, user_call_site
from .error_sanitization import sanitize_error_snapshot
from .logger import get_logger
from .span_kind import SEMANTIC_SPAN_KINDS, resolve_explicit_span_kind
from .vcs import DIRTY, REVISION, CommitIdentity

logger = get_logger()


def _sanitize_termination_reason(reason: Any) -> str:
    printable = "".join(
        " " if ord(char) < 32 or 127 <= ord(char) <= 159 else char
        for char in str(reason or "shutdown")
    )
    return (" ".join(printable.split()) or "shutdown")[:256]


def _verification_marker_from_env() -> Optional[str]:
    for entry in os.getenv("OTEL_RESOURCE_ATTRIBUTES", "").split(","):
        key, separator, value = entry.partition("=")
        if not separator or unquote(key.strip()) != "neatlogs.verification.marker":
            continue
        marker = unquote(value.strip())
        return marker if 0 < len(marker) <= 128 else None
    return None


def _is_neatlogs_scope_span(span: Any) -> bool:
    """True if the span was created by a neatlogs tracer (scope name 'neatlogs.*').

    Used to avoid emitting a completion marker for a FOREIGN root span when
    neatlogs is sharing a user's global TracerProvider (their own OTel/Langfuse
    setup) — their spans pass through this processor but must not trigger
    neatlogs-side finalization."""
    try:
        scope = getattr(span, "instrumentation_scope", None)
        return str(getattr(scope, "name", "") or "").startswith("neatlogs")
    except Exception:
        return False


# Instrumentation scopes that produce HTTP transport spans. Neatlogs does not
# export transport spans; provider wrappers and manual semantic spans capture the
# meaningful LLM/tool/retrieval operation instead.
_HTTP_INSTRUMENTATION_SCOPES = (
    "opentelemetry.instrumentation.urllib",  # covers urllib and urllib3
    "opentelemetry.instrumentation.requests",
    "opentelemetry.instrumentation.httpx",
    "opentelemetry.instrumentation.aiohttp_client",
    "opentelemetry.instrumentation.aiohttp_server",
)

_HTTP_ATTRIBUTE_KEYS = (
    "http.method",
    "http.request.method",
    "http.url",
    "http.route",
    "url.full",
)


def is_http_span(span) -> bool:
    """Return whether a span represents HTTP transport rather than AI semantics."""
    try:
        attrs = span.attributes or {}
        resolved_kind = resolve_explicit_span_kind(attrs).upper()
        if resolved_kind == "HTTP":
            return True
        if resolved_kind in SEMANTIC_SPAN_KINDS:
            return False
        scope = getattr(span, "instrumentation_scope", None)
        scope_name = getattr(scope, "name", "") or ""
        if scope_name.startswith(_HTTP_INSTRUMENTATION_SCOPES):
            return True
        return getattr(span, "kind", None) == SpanKind.CLIENT and any(
            key in attrs for key in _HTTP_ATTRIBUTE_KEYS
        )
    except Exception:
        return False


def _is_local_root(span: Any) -> bool:
    """The first span this service records: no parent, or a parent in another service."""
    return span.parent is None or bool(getattr(span.parent, "is_remote", False))


def live_trace_root(span: Any, provider: Any) -> Optional[Span]:
    """The live root this service opened above ``span``, if ``provider`` records that span.

    Found through the span's own parents, never by trace ID: requests from another service can
    share one trace ID while having separate roots here, even in different Clients.
    """
    processors = getattr(getattr(provider, "_active_span_processor", None), "_span_processors", ())
    neatlogs_processors = [p for p in processors if isinstance(p, NeatlogsSpanProcessor)]
    span_id = span.get_span_context().span_id
    for processor in neatlogs_processors:
        root = processor.local_root(span_id)
        if root is not None:
            return root
    # A wrapper-only setup has no Neatlogs processor to ask; its spans are their own root.
    owned = getattr(span, "resource", None) is getattr(provider, "resource", provider)
    return span if owned and not neatlogs_processors else None


# Spans from these scopes record their own location (definition or call site).
_SELF_LOCATED_SCOPES = ("neatlogs.decorators", "neatlogs.core.context")
_CODE_LOCATION_KEYS = ("code.file.path", "neatlogs.code.file.path", "code.filepath")


def _apply_call_site(span: Span) -> None:
    """Record where application code started an auto-captured span."""
    try:
        scope = getattr(getattr(span, "instrumentation_scope", None), "name", "") or ""
        if scope.startswith(_SELF_LOCATED_SCOPES):
            return
        attrs = span.attributes or {}
        if any(key in attrs for key in _CODE_LOCATION_KEYS):
            return
        site = user_call_site()
        if site:
            span.set_attributes(site)
    except Exception:
        pass


def _apply_vcs_dirty(span: Span, identity: Optional[CommitIdentity]) -> None:
    try:
        if identity and identity.has_changes(span.resource.attributes.get(REVISION)):
            span.set_attribute(DIRTY, True)
    except Exception:
        pass


class NeatlogsSpanProcessor(SpanProcessor):
    def __init__(
        self,
        debug: bool = False,
        mask: Optional[Callable[[Dict[str, Any]], Any]] = None,
        emit_completion_markers: bool = True,
        own_all_spans: bool = False,
        environment: Optional[str] = None,
        release: Optional[str] = None,
        commit_identity: Optional[CommitIdentity] = None,
    ):
        self.debug = debug
        self._commit_identity = commit_identity
        self.mask = mask
        self.emit_completion_markers = emit_completion_markers
        self.own_all_spans = own_all_spans
        self.environment = environment
        self.release = release
        self._capture_code_location = capture_enabled()
        self._trace_step_seq = StepSequenceTracker()

        self._init_processor()
        self._init_file_logging()

        self.perf_stats = {
            "on_start_time": 0.0,
            "on_end_time": 0.0,
            "spans_processed": 0,
            "spans_exported": 0,
        }
        # Track parent span IDs scheduled for suppression (RETRIEVER dedup)
        self._retrievers_to_suppress: set = set()
        # Per-trace child I/O accumulator for root backfill (see on_end §1b):
        #   trace_id(int) -> {parent_hex: {"in_ts","in_val","out_ts","out_val"}}
        self._trace_child_io: dict = {}
        # Child spans can end concurrently with their root. Keep capacity,
        # read/modify, and root-drain operations in one critical section, and
        # remember recently closed traces so a late child cannot reopen one.
        self._trace_child_io_lock = threading.RLock()
        self._closed_trace_io: set[int] = set()
        self._closed_trace_io_order: deque[int] = deque()
        # Spans are normally closed by their context manager/decorator. Keep a
        # lifecycle registry as a last line of defence for process
        # shutdown: OpenTelemetry cannot export an open span, and a root that
        # never ends cannot emit the completion marker used by finalization.
        # Only spans created by a Neatlogs instrumentation scope are tracked so
        # a shared provider never lets us end another observability SDK's spans.
        self._active_spans: dict[int, Span] = {}
        self._active_spans_lock = threading.RLock()
        self._owned_span_ids: set[int] = set()
        self._ownership_context_key = context_api.create_key("neatlogs.span_processor.owner")
        self._ownership_context_token = object()
        self._downstream_condition = threading.Condition(self._active_spans_lock)
        self._downstream_pending: set[int] = set()
        self._closing_reason: Optional[str] = None
        self._closed = False
        self._completion_eligible_roots: set[int] = set()
        # The live local root above each span, by span ID, dropped when that root ends.
        self._local_roots: Dict[int, Span] = {}
        self._root_members: Dict[int, List[int]] = {}
        self._completion_coordination_enabled = False

    def _init_processor(self) -> None:
        base_path = os.path.dirname(os.path.dirname(__file__))
        mapping_path = os.path.join(base_path, "config", "attribute-mapping.json")
        try:
            with open(mapping_path, "r") as f:
                mapping_config = json.load(f)
        except Exception as e:
            logger.error(f"Failed to load attribute-mapping.json: {e}")
            mapping_config = {}
        self.unified_processor = UnifiedAttributeProcessor(
            mapping_config=mapping_config,
            debug=self.debug,
        )

    def _init_file_logging(self) -> None:
        # Raw OTel span JSON (before attribute normalization)
        self._log_raw_spans_enabled = self.debug or (
            os.getenv("NEATLOGS_LOG_RAW_SPANS", "").lower() in ["true", "1", "yes"]
        )
        self._raw_log_file_handle = None
        if self._log_raw_spans_enabled:
            raw_path = os.path.join(
                os.getcwd(), os.getenv("NEATLOGS_LOG_RAW_SPANS_FILE", "spans_raw_optimized.log")
            )
            try:
                self._raw_log_file_handle = open(raw_path, "a", encoding="utf-8")
            except Exception:
                self._raw_log_file_handle = None

        # Processed span dict (after normalization — human-readable JSON lines)
        self._log_processed_spans_enabled = os.getenv("NEATLOGS_LOG_SPANS", "").lower() in [
            "true",
            "1",
            "yes",
        ]
        self._processed_log_file_handle = None
        if self._log_processed_spans_enabled:
            processed_path = os.path.join(
                os.getcwd(), os.getenv("NEATLOGS_LOG_SPANS_FILE", "spans_optimized.log")
            )
            try:
                self._processed_log_file_handle = open(processed_path, "a", encoding="utf-8")
                logger.info(f"Processed span logging enabled: {processed_path}")
            except Exception:
                self._processed_log_file_handle = None

    def _record_local_root(self, span: Span) -> None:
        """Call with ``_active_spans_lock`` held."""
        span_id = span.context.span_id
        root = None if _is_local_root(span) else self._local_roots.get(span.parent.span_id)
        if root is None:
            root = span
            self._root_members[span_id] = []
        self._local_roots[span_id] = root
        self._root_members[root.context.span_id].append(span_id)

    def local_root(self, span_id: int) -> Optional[Span]:
        with self._active_spans_lock:
            return self._local_roots.get(span_id)

    def on_start(self, span: Span, parent_context: Optional[Context] = None) -> None:
        if self._closed:
            return
        start_time = time.perf_counter()
        try:
            is_completion_marker = span.name == "neatlogs.trace.complete"
            owned = False
            with self._active_spans_lock:
                parent_id = span.parent.span_id if span.parent is not None else None
                context_owned = (
                    parent_context is not None
                    and context_api.get_value(self._ownership_context_key, parent_context)
                    is self._ownership_context_token
                )
                # Framework auto-instrumentation uses its own scope name. Once
                # it nests under a Neatlogs span it is part of the SDK-owned
                # trace and must close before that parent. Foreign roots on a
                # shared provider remain outside the registry.
                owned = (
                    self.own_all_spans
                    or context_owned
                    or _is_neatlogs_scope_span(span)
                    or parent_id in self._active_spans
                )
                if owned and not is_completion_marker:
                    self._record_local_root(span)
                    from ..replay.session import stamp_replay_span

                    stamp_replay_span(span)
                    if not is_http_span(span):
                        try:
                            seq = self._trace_step_seq.next_seq(span.context.trace_id)
                            span.set_attribute("neatlogs.step.seq", seq)
                        except Exception:
                            pass
                    apply_provenance_attributes(
                        span,
                        environment=self.environment,
                        release=self.release,
                        is_root=span.parent is None,
                    )
                    _apply_vcs_dirty(span, self._commit_identity)
                    self._active_spans[span.context.span_id] = span
                    self._owned_span_ids.add(span.context.span_id)
                    marker = _verification_marker_from_env()
                    if marker:
                        span.set_attribute("neatlogs.verification.marker", marker)
                closing_reason = self._closing_reason

            # A tracer cached by application code can race shutdown. End that
            # newly-started SDK span immediately so it cannot remain open after
            # the shutdown snapshot. Completion markers are deliberately exempt.
            if owned and not is_completion_marker and closing_reason:
                self._mark_interrupted(span, closing_reason)
                span.end()
                return
            if owned and not is_completion_marker and self._capture_code_location:
                _apply_call_site(span)

            # Stamp request-scoped identity (neatlogs.identify()) onto EVERY root
            # span as a fallback. trace()/@span set it explicitly after creation
            # (overriding this); direct-provider auto-roots stamp it themselves.
            # This catch-all is what lets identify() reach FRAMEWORK auto-roots
            # (langchain, openai-agents, strands, ...) whose roots don't stamp it.
            # Also stamps metadata from neatlogs.wrap(..., **workflow_attrs)
            # while a metadata-bound wrapped client call is active. Both helpers
            # no-op when their context is inactive; child spans are skipped.
            if span.parent is None:
                from .._wrap_utils import apply_wrap_context_attributes
                from .end_user import apply_end_user_attributes
                from .session import apply_session_attributes

                apply_wrap_context_attributes(span, is_root=True)
                apply_session_attributes(span, None, is_root=True)
                apply_end_user_attributes(span, None, None, is_root=True)

            span_kind = span.attributes.get("openinference.span.kind") if span.attributes else None

            is_llm_span = (
                span_kind == "LLM"
                or "chat" in span.name.lower()
                or "completion" in span.name.lower()
                or "generate" in span.name.lower()
                or "embedding" in span.name.lower()
            )
            if not is_llm_span:
                return

            from opentelemetry.context import get_current, get_value

            from ..prompt.template import PromptContext, UserPromptContext

            ctx = get_current()
            variables_json = get_value("neatlogs.system_prompt_variables", context=ctx)
            template = get_value("neatlogs.system_prompt_template", context=ctx)
            prompt_key = get_value("neatlogs.system_prompt_key", context=ctx)
            version_val = get_value("neatlogs.prompt_version", context=ctx)

            if not variables_json:
                captured_vars = PromptContext.get_variables()
                if captured_vars:
                    variables_json = json.dumps(captured_vars, default=str)

            if not template:
                captured_template = PromptContext.get_template()
                if captured_template:
                    template = captured_template

            user_template = get_value("neatlogs.user_prompt_template", context=ctx)
            user_variables_json = get_value("neatlogs.user_prompt_variables", context=ctx)

            if not user_template:
                captured_user_template = UserPromptContext.get_template()
                if captured_user_template:
                    user_template = captured_user_template

            if not user_variables_json:
                captured_user_vars = UserPromptContext.get_variables()
                if captured_user_vars:
                    user_variables_json = json.dumps(captured_user_vars, default=str)

            if self.debug:
                logger.debug(f"[SpanProcessor.on_start] LLM span '{span.name}' starting")
                logger.debug(f"  variables_json from context: {variables_json}")
                logger.debug(f"  template from context: {template}")
                logger.debug(f"  version from context: {version_val}")
                logger.debug(f"  user_template from context: {user_template}")
                logger.debug(f"  user_variables_json from context: {user_variables_json}")

            if variables_json:
                span.set_attribute("llm.prompt_template_variables", variables_json)
            if template:
                span.set_attribute("llm.prompt_template", template)
                existing_prompt_key = (span.attributes or {}).get("neatlogs.llm.prompt_key") or (
                    span.attributes or {}
                ).get("traceloop.prompt.key")
                if prompt_key and not existing_prompt_key:
                    span.set_attribute("neatlogs.llm.prompt_key", prompt_key)
            if version_val:
                span.set_attribute("llm.prompt_template.version", version_val)
            if user_template:
                span.set_attribute("llm.user_prompt_template", user_template)
            if user_variables_json:
                span.set_attribute("llm.user_prompt_template_variables", user_variables_json)
        finally:
            self.perf_stats["on_start_time"] += time.perf_counter() - start_time

    def on_end(self, span: ReadableSpan) -> None:
        with self._active_spans_lock:
            self._active_spans.pop(span.context.span_id, None)
            for member in self._root_members.pop(span.context.span_id, ()):
                self._local_roots.pop(member, None)
            if span.parent is None and not any(
                active.context.trace_id == span.context.trace_id
                for active in self._active_spans.values()
            ):
                self._trace_step_seq.release(span.context.trace_id)
            if self._completion_coordination_enabled:
                self._downstream_pending.add(span.context.span_id)
        if self._closed:
            return

        # Skip processing for internal completion markers — they only need to
        # be exported as-is by the downstream BatchSpanProcessor.
        if span.name == "neatlogs.trace.complete":
            return

        # Never normalize, backfill from, log, or export HTTP transport spans.
        if is_http_span(span):
            if self.debug:
                logger.debug(
                    f"[SpanProcessor] Dropping HTTP transport span '{span.name}' "
                    f"(scope={getattr(getattr(span, 'instrumentation_scope', None), 'name', '')})"
                )
            return

        start_time = time.perf_counter()
        self.perf_stats["spans_processed"] += 1

        try:
            if self.debug:
                logger.debug(f"[SpanProcessor.on_end] Span ending: {span.name}")

            # 1. Log raw OTel span (before any processing)
            per_span_mask = bool((span.attributes or {}).get("neatlogs.mask_id"))
            if (
                not self.mask
                and not per_span_mask
                and self._raw_log_file_handle
                and not self._raw_log_file_handle.closed
            ):
                try:
                    self._raw_log_file_handle.write(self._safe_raw_span_json(span) + "\n")
                    self._raw_log_file_handle.flush()
                except Exception as e:
                    logger.warning(f"Failed to write span to raw log file: {e}")

            # 1b. Root I/O backfill. Children close before their root (nested spans),
            # so by the time a root span ends we've already seen every descendant's
            # I/O. If the root carries no input/output of its own — e.g. a
            # neatlogs.trace(kind="WORKFLOW") wrapper around a chain/graph — borrow the
            # earliest-starting direct child's input and the latest-starting direct
            # child's output so the trace row isn't blank. Mirrors the backend's
            # argMin(input)/argMax(output) borrow, but client-side and without its
            # single-I/O-child restriction. Runs BEFORE normalization so the injected
            # input.value/output.value are mapped like any other span's.
            self._accumulate_or_backfill_root_io(span)

            # 2. Process and normalize attributes
            unified_attrs = self.unified_processor.process(span)
            if (
                unified_attrs.get("neatlogs.replay.outcome") == "HIT"
                and str(unified_attrs.get("neatlogs.span.kind", "")).lower() == "llm"
            ):
                for key in list(unified_attrs):
                    if key.startswith(
                        ("neatlogs.llm.token_count.", "neatlogs.llm.cost", "gen_ai.usage.")
                    ):
                        unified_attrs[key] = 0

            # 3. Filter large tokenized arrays for EMBEDDING/VECTOR_STORE spans
            nl_kind = unified_attrs.get("neatlogs.span.kind")
            if nl_kind in ("embedding", "vector_store"):
                skip_output = unified_attrs.get("neatlogs._skip_output_value") == True

                keys_to_remove = []
                for key in unified_attrs.keys():
                    if (
                        "input_messages" in key
                        or "output_messages" in key
                        or "gen_ai.prompt" in key
                        or "gen_ai.completion" in key
                        or ".content" in key
                    ):
                        keys_to_remove.append(key)
                    elif skip_output and key == "neatlogs.embedding.output":
                        # Drop only the large output vector. Keep
                        # neatlogs.embedding.input — it's the (human-readable) text
                        # being embedded, not a large payload, and downstream
                        # simplification needs it to avoid treating the span as empty.
                        keys_to_remove.append(key)

                for key in keys_to_remove:
                    unified_attrs.pop(key, None)

                if self.debug and keys_to_remove:
                    logger.debug(
                        f"[EMBEDDING Filter] Removed {len(keys_to_remove)} large attribute keys "
                        f"from {nl_kind} span (skip_output={skip_output})"
                    )

            # 4. Filter prompt template keys for non-LLM spans
            nl_kind = unified_attrs.get("neatlogs.span.kind")
            if nl_kind not in ("llm", "embedding", "crewai_task") and span.name != "PromptTemplate":
                for k in (
                    "neatlogs.llm.prompt_template",
                    "neatlogs.llm.prompt_template_variables",
                    "neatlogs.llm.prompt_template.version",
                    "neatlogs.llm.prompt_key",
                ):
                    unified_attrs.pop(k, None)

            if span.name == "PromptTemplate":
                unified_attrs.setdefault("neatlogs.internal", True)
                unified_attrs["neatlogs.span.kind"] = "Neatlogs.INTERNAL"

            # 4b. Retriever span dedup: when a neatlogs RETRIEVER ends inside an OI
            # RETRIEVER parent, schedule the OI parent for suppression.
            # Then when the OI parent ends, mark it as internal.
            if nl_kind == "retriever":
                is_internal = unified_attrs.get("neatlogs.internal", False)
                # When a neatlogs (internal) RETRIEVER ends, schedule its OI parent
                # for suppression. OI attributes are set after span start so we can't
                # track parent type in on_start — instead the nl_kind == "retriever"
                # gate below ensures only RETRIEVER parents actually get suppressed.
                if is_internal and span.parent:
                    self._retrievers_to_suppress.add(span.parent.span_id)
                if span.context.span_id in self._retrievers_to_suppress:
                    self._retrievers_to_suppress.discard(span.context.span_id)
                    unified_attrs["neatlogs.internal"] = True
                    # Do NOT change neatlogs.span.kind — "retriever" must be preserved
                    # so the backend stores span_type = "RETRIEVER" correctly.
                    if self.debug:
                        logger.debug(
                            f"[Retriever Merge] Marked OI retriever '{span.name}' as internal "
                            f"(had neatlogs retriever child)"
                        )

            # 5. Build resource attributes
            resource_attrs = {}
            if span.resource and span.resource.attributes:
                for key, value in span.resource.attributes.items():
                    if isinstance(value, (str, int, float, bool)):
                        resource_attrs[key] = value
                    elif isinstance(value, (list, tuple)):
                        resource_attrs[key] = list(value)
                    else:
                        resource_attrs[key] = str(value)

                if self.debug and "neatlogs.tags" in resource_attrs:
                    logger.debug(
                        f"[Tags] Span {span.name}: resource.neatlogs.tags = {resource_attrs['neatlogs.tags']}"
                    )

            trace_id = f"{span.context.trace_id:032x}"
            span_id = f"{span.context.span_id:016x}"
            parent_span_id = f"{span.parent.span_id:016x}" if span.parent else None

            if parent_span_id == span_id:
                if self.debug:
                    logger.warning(
                        "[SpanProcessor] Detected self-parenting span. "
                        f"trace_id={trace_id} span_id={span_id} name={span.name}. "
                        "Setting parent_span_id=None."
                    )
                parent_span_id = None

            # 6. Run normalization with only fields the transforms consume.
            # Event/resource/status dictionaries are materialized only for the
            # opt-in processed debug log, keeping the production hot path lean.
            normalized_span = {
                "name": span.name,
                "kind": (unified_attrs.get("neatlogs.span.kind", "UNKNOWN") or "UNKNOWN"),
                "attributes": unified_attrs,
            }

            # 7. Per-span post-processing (framework span name normalization, CrewAI tasks)
            results = self._normalize_framework_span_names([normalized_span])
            normalized_span = results[0] if results else normalized_span
            results = self._inject_crewai_task_templates([normalized_span])
            normalized_span = results[0] if results else normalized_span

            # Write normalized neatlogs.* keys onto the still-mutable OTel span.
            # Masking happens later, once, on a clone in the batched exporter worker.
            final_attrs = normalized_span.get("attributes") or {}
            try:
                span_attrs = span._attributes
                if span_attrs is not None:
                    was_immutable = getattr(span_attrs, "_immutable", False)
                    if was_immutable:
                        span_attrs._immutable = False
                    try:
                        for _k, _v in final_attrs.items():
                            if isinstance(_v, (str, int, float, bool)):
                                span_attrs[_k] = _v
                            elif isinstance(_v, (list, tuple)) and all(
                                isinstance(_i, (str, int, float, bool)) for _i in _v
                            ):
                                span_attrs[_k] = list(_v)
                        if final_attrs.get("neatlogs.span.kind") == "http":
                            self.unified_processor.sanitize_http_attributes(span_attrs)
                            for key in (
                                "input.value",
                                "input.mime_type",
                                "output.value",
                                "output.mime_type",
                                "neatlogs.http.input",
                                "neatlogs.http.input_mime_type",
                                "neatlogs.http.output",
                                "neatlogs.http.output_mime_type",
                            ):
                                if key not in final_attrs:
                                    span_attrs.pop(key, None)
                    finally:
                        if was_immutable:
                            span_attrs._immutable = True

            except Exception as _wb_exc:
                if self.debug:
                    logger.debug(f"[SpanProcessor] Attr write-back failed: {_wb_exc}")

            if (
                not self.mask
                and not per_span_mask
                and self._processed_log_file_handle
                and not self._processed_log_file_handle.closed
            ):
                try:
                    span_data = {
                        "trace_id": trace_id,
                        "span_id": span_id,
                        "parent_span_id": parent_span_id,
                        "name": normalized_span.get("name") or span.name,
                        "kind": normalized_span.get("kind") or "UNKNOWN",
                        "start_time": span.start_time,
                        "end_time": span.end_time,
                        "duration_ns": span.end_time - span.start_time if span.end_time else None,
                        "attributes": final_attrs,
                        "resource": {"attributes": resource_attrs},
                        "status": {
                            "code": span.status.status_code.name,
                            "description": span.status.description,
                        },
                        "events": self._serialize_span_events(span),
                    }
                    sanitize_error_snapshot(span_data)
                    self._processed_log_file_handle.write(json.dumps(span_data) + "\n")
                    self._processed_log_file_handle.flush()
                except Exception as e:
                    logger.warning(f"Failed to write span to processed log file: {e}")

            self.perf_stats["spans_exported"] += 1

            # Emit a completion marker when a NEATLOGS root span ends so the backend
            # knows the trace is complete and can trigger simplification. Guard on
            # scope: when neatlogs reuses a user's global TracerProvider (their own
            # OTel/Langfuse setup), this processor also sees their FOREIGN spans —
            # we must not emit a marker for a foreign root (it would trigger
            # finalization for a trace that has no neatlogs spans, or dangle).
            if not span.parent and self.owns_span(span):
                if self.emit_completion_markers:
                    self._emit_completion_marker(span, trace_id, resource_attrs)
                elif self._completion_coordination_enabled:
                    with self._active_spans_lock:
                        self._completion_eligible_roots.add(span.context.span_id)

        finally:
            if not self._completion_coordination_enabled:
                with self._active_spans_lock:
                    self._owned_span_ids.discard(span.context.span_id)
            self.perf_stats["on_end_time"] += time.perf_counter() - start_time

    def owned_span_context(self, context: Optional[Context] = None) -> Context:
        """Mark a tracer start as owned by this processor without claiming peers.

        This is used by ``Client`` when it is attached to a caller-supplied
        provider. The marker exists only in OTel context; it is not exported as a
        span attribute and therefore cannot affect customer telemetry.
        """
        base = context if context is not None else context_api.get_current()
        return context_api.set_value(
            self._ownership_context_key,
            self._ownership_context_token,
            base,
        )

    def end_active_spans(self, reason: str = "shutdown") -> int:
        """End active Neatlogs spans child-first before provider shutdown.

        Ending the root through the normal SDK span lifecycle emits
        ``neatlogs.trace.complete``. The interruption attributes make recovery
        explicit without inventing a second root or bypassing normal export.
        Concurrent normal ``end()`` calls are safe: OpenTelemetry span end is
        idempotent and ``on_end`` removes each span from the live registry.
        """
        # Claim the current registry in one critical section.  ``span.end()``
        # synchronously calls ``on_end()``, and shutdown can also race a normal
        # application ``end()`` from another thread.  Removing the snapshot up
        # front makes concurrent/re-entrant shutdown calls idempotent while the
        # SDK span's own recording guard handles a normal end that wins the race.
        clean_reason = self.begin_shutdown(reason)
        with self._active_spans_lock:
            active_by_id = self._active_spans
            self._active_spans = {}
        active = list(active_by_id.values())

        if not active:
            return 0

        active_ids = {span.context.span_id for span in active}

        def depth(span: Span) -> int:
            current = span
            seen: set[int] = set()
            value = 0
            while current.parent is not None and current.parent.span_id in active_ids:
                parent_id = current.parent.span_id
                if parent_id in seen:
                    break
                seen.add(parent_id)
                value += 1
                parent = active_by_id.get(parent_id)
                if parent is None:
                    break
                current = parent
            return value

        ended = 0
        for span in sorted(active, key=depth, reverse=True):
            try:
                if not span.is_recording():
                    continue
                self._mark_interrupted(span, clean_reason)
                span.end()
                ended += 1
            except Exception as exc:
                logger.warning(f"Failed to end active span during {clean_reason}: {exc}")
        return ended

    def begin_shutdown(self, reason: str = "shutdown") -> str:
        clean_reason = _sanitize_termination_reason(reason)
        with self._active_spans_lock:
            if self._closing_reason is None:
                self._closing_reason = clean_reason
            return self._closing_reason

    def enable_completion_coordination(self) -> None:
        self._completion_coordination_enabled = True

    def mark_downstream_complete(self, span: ReadableSpan) -> None:
        with self._downstream_condition:
            self._downstream_pending.discard(span.context.span_id)
            self._owned_span_ids.discard(span.context.span_id)
            self._downstream_condition.notify_all()

    def wait_for_downstream(self, timeout_millis: int = 30000) -> bool:
        deadline = time.monotonic() + max(timeout_millis, 0) / 1000
        with self._downstream_condition:
            while self._downstream_pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._downstream_condition.wait(remaining)
            return True

    @staticmethod
    def _mark_interrupted(span: Span, clean_reason: str) -> None:
        span.set_attribute("neatlogs.trace.interrupted", True)
        span.set_attribute("neatlogs.trace.termination.reason", clean_reason)
        # Interruption is neither application success nor application failure.
        # Preserve the status the application/framework already supplied; an
        # unfinished UNSET span remains UNSET and metadata records why it ended.
        span.add_event(
            "neatlogs.trace.interrupted",
            {"neatlogs.trace.termination.reason": clean_reason},
        )

    def owns_span(self, span: ReadableSpan) -> bool:
        with self._active_spans_lock:
            context_owned = span.context.span_id in self._owned_span_ids
        return self.own_all_spans or context_owned or _is_neatlogs_scope_span(span)

    def consume_completion_eligibility(self, span: ReadableSpan) -> bool:
        span_id = span.context.span_id
        with self._active_spans_lock:
            if self._closed or span_id not in self._completion_eligible_roots:
                return False
            self._completion_eligible_roots.discard(span_id)
            return True

    def _accumulate_or_backfill_root_io(self, span: ReadableSpan) -> None:
        """Client-side root I/O backfill for I/O-less roots.

        Non-root spans: record raw input.value/output.value keyed by
        (trace_id, parent_span_id), keeping the earliest-started input and the
        latest-started output per parent.

        Root spans: if the root set no input.value/output.value of its own, borrow
        from its DIRECT children — earliest child's input, latest child's output —
        so the trace row isn't blank. Direct-child (not any-descendant) borrow keeps
        the root's output equal to its immediate child's final result rather than a
        deep grandchild's intermediate blob. Strict fallback: a root that already
        carries I/O (e.g. @span capturing args/return, or a framework integration
        that stamps its own root) is never overwritten. Runs at on_end BEFORE
        normalization, so it reads the raw input.value/output.value keys.
        """
        try:
            attrs = dict(span.attributes or {})
            if span.kind == SpanKind.CLIENT and self.unified_processor._looks_like_http(attrs):
                self.unified_processor._add_http_canonical_io(attrs)

            def _nonempty(key):
                v = attrs.get(key)
                return v if isinstance(v, str) and v.strip() else None

            trace_id = span.context.trace_id

            if span.parent is not None:
                in_val = _nonempty("input.value")
                out_val = _nonempty("output.value")
                if in_val is None and out_val is None:
                    return
                parent_hex = f"{span.parent.span_id:016x}"
                ts = span.start_time or 0
                # Bound memory: buckets are freed when their root ends, but a rootless
                # trace would leak. Stop tracking NEW traces past a cap (existing
                # buckets still fill and drain normally).
                with self._trace_child_io_lock:
                    if trace_id in self._closed_trace_io:
                        return
                    if trace_id not in self._trace_child_io and len(self._trace_child_io) >= 10000:
                        return
                    per_trace = self._trace_child_io.setdefault(trace_id, {})
                    agg = per_trace.setdefault(parent_hex, {})
                    if in_val is not None and ("in_ts" not in agg or ts < agg["in_ts"]):
                        agg["in_ts"], agg["in_val"] = ts, in_val
                    if out_val is not None and ("out_ts" not in agg or ts >= agg["out_ts"]):
                        agg["out_ts"], agg["out_val"] = ts, out_val
                return

            # Root span: backfill from accumulated direct children, then drop the
            # per-trace bucket (the trace is complete once its root ends).
            with self._trace_child_io_lock:
                per_trace = self._trace_child_io.pop(trace_id, None)
                if trace_id not in self._closed_trace_io:
                    if len(self._closed_trace_io_order) >= 10000:
                        expired = self._closed_trace_io_order.popleft()
                        self._closed_trace_io.discard(expired)
                    self._closed_trace_io.add(trace_id)
                    self._closed_trace_io_order.append(trace_id)
            if not per_trace:
                return
            root_hex = f"{span.context.span_id:016x}"
            agg = per_trace.get(root_hex)
            if not agg:
                return
            span_attrs = span._attributes
            if span_attrs is None:
                return
            # neatlogs.stream.incomplete marks an aborted stream; capture_incomplete is
            # what _wrap_utils._mark_chunk_overflow sets when chunks were dropped. Both
            # mean the root has no trustworthy output, so neither may be backfilled.
            stream_incomplete = (
                attrs.get("neatlogs.stream.incomplete") in (True, "true")
                or attrs.get("neatlogs.stream.capture_incomplete") in (True, "true")
            )
            want_in = _nonempty("input.value") is None and agg.get("in_val")
            want_out = (
                not stream_incomplete and _nonempty("output.value") is None and agg.get("out_val")
            )
            if not (want_in or want_out):
                return
            # A root created by neatlogs.trace()/@span is already ended (immutable
            # BoundedAttributes) by the time its on_end fires. Lift the immutable flag
            # to add our borrowed keys, then restore it. (§7c relies on the same
            # attribute write-back but silently no-ops on immutable roots.)
            was_immutable = getattr(span_attrs, "_immutable", False)
            if was_immutable:
                span_attrs._immutable = False
            try:
                if want_in:
                    span_attrs["input.value"] = agg["in_val"]
                if want_out:
                    span_attrs["output.value"] = agg["out_val"]
            finally:
                if was_immutable:
                    span_attrs._immutable = True
        except Exception as exc:
            if self.debug:
                logger.debug(f"[SpanProcessor] Root I/O backfill skipped: {exc}")

    def _safe_raw_span_json(self, span: ReadableSpan) -> str:
        payload = json.loads(span.to_json())
        sanitize_error_snapshot(payload)
        attrs = payload.get("attributes") or {}
        if span.kind == SpanKind.CLIENT and self.unified_processor._looks_like_http(attrs):
            self.unified_processor._add_http_canonical_io(attrs)
            for event in payload.get("events") or ():
                event_attrs = event.get("attributes") if isinstance(event, dict) else None
                if isinstance(event_attrs, dict):
                    self.unified_processor.sanitize_http_attributes(event_attrs)
        return json.dumps(payload)

    @staticmethod
    def _serialize_span_events(span: ReadableSpan) -> List[Dict[str, Any]]:
        """Materialize events only for the opt-in processed debug file."""

        if not span.events:
            return []
        return [
            {
                "name": event.name,
                "timestamp": event.timestamp,
                "attributes": dict(event.attributes) if event.attributes else {},
            }
            for event in span.events
        ]

    def _emit_completion_marker(
        self,
        root_span: ReadableSpan,
        trace_id: str,
        resource_attrs: dict,
        marker_tracer=None,
    ) -> None:
        """Emit a neatlogs.trace.complete span so the backend triggers simplification."""
        try:
            from opentelemetry import trace as otel_trace
            from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags

            # Build a context that sits in the same trace but has no parent,
            # matching the old SDK's completion_marker behaviour.
            span_ctx = SpanContext(
                trace_id=root_span.context.trace_id,
                span_id=root_span.context.span_id,
                is_remote=False,
                trace_flags=TraceFlags(TraceFlags.SAMPLED),
            )
            ctx = otel_trace.set_span_in_context(NonRecordingSpan(span_ctx))
            # Resolve the marker's tracer from the provider neatlogs registered
            # (a private provider never installed globally, in isolated mode) so
            # the completion marker is NEVER emitted into a co-tenant's pipeline
            # (e.g. the user's Langfuse provider). Fall back to global otherwise.
            from .._wrap_utils import get_neatlogs_provider

            _nl_provider = get_neatlogs_provider()
            tracer = marker_tracer or (
                _nl_provider.get_tracer("neatlogs.internal")
                if _nl_provider is not None
                else otel_trace.get_tracer("neatlogs.internal")
            )
            marker = tracer.start_span("neatlogs.trace.complete", context=ctx)
            marker.set_attribute("neatlogs.trace.complete", True)
            marker.set_attribute("neatlogs.internal", True)
            marker.set_attribute("neatlogs.span.kind", "Neatlogs.INTERNAL")
            # Copy resource tags so the backend can route the marker correctly.
            if resource_attrs.get("neatlogs.tags"):
                marker.set_attribute("neatlogs.tags", resource_attrs["neatlogs.tags"])
            marker.end()
            if self.debug:
                logger.debug(f"[SpanProcessor] Emitted completion marker for trace {trace_id}")
        except Exception as e:
            logger.warning(f"[SpanProcessor] Failed to emit completion marker: {e}")

    def _normalize_framework_span_names(self, spans: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        for s in spans:
            name = s.get("name") or ""
            kind = s.get("kind") or (s.get("attributes") or {}).get("neatlogs.span.kind")
            if kind != "task" or not name.endswith(".task"):
                continue

            attrs = s.get("attributes") or {}
            if not any(k.startswith("neatlogs.crewai.") for k in attrs.keys()):
                continue

            desc = name[: -len(".task")].rstrip()
            while desc.endswith("."):
                desc = desc[:-1].rstrip()

            if desc:
                attrs.setdefault("neatlogs.task.description", desc)
            s["name"] = "crewai.task"
            s["attributes"] = attrs

        return spans

    def _inject_crewai_task_templates(self, spans: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        from .crewai_task_registry import pop_entry

        for s in spans:
            attrs = s.get("attributes") or {}
            task_id = attrs.get("neatlogs.task.id")
            if not task_id:
                continue
            entry = pop_entry(str(task_id))
            if not entry:
                continue
            tpl_str, vars_json = entry
            attrs["neatlogs.task.user_prompt_template"] = tpl_str
            if vars_json:
                attrs["neatlogs.task.user_prompt_template_variables"] = vars_json
            attrs["neatlogs.span.kind"] = "crewai_task"
            s["attributes"] = attrs

        return spans

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        # Flushing is handled by BatchSpanProcessor downstream.
        return True

    def shutdown(self) -> None:
        self._closed = True
        self._log_performance_stats()
        if self._raw_log_file_handle:
            try:
                self._raw_log_file_handle.close()
            except Exception as e:
                logger.warning(f"Failed to close raw log file handle: {e}")
        if self._processed_log_file_handle:
            try:
                self._processed_log_file_handle.close()
            except Exception as e:
                logger.warning(f"Failed to close processed log file handle: {e}")

    def _log_performance_stats(self) -> None:
        if not self.debug:
            return
        stats = self.perf_stats
        if stats["spans_processed"] == 0:
            return
        total_time = stats["on_start_time"] + stats["on_end_time"]
        avg_ms = (total_time / stats["spans_processed"]) * 1000
        try:
            logger.info(
                f"Neatlogs overhead: {total_time * 1000:.2f}ms total, {avg_ms:.3f}ms/span "
                f"({stats['spans_processed']} spans processed, "
                f"{stats['spans_exported']} spans logged)"
            )
        except (ValueError, OSError):
            pass


class CompletionMarkerSpanProcessor(SpanProcessor):
    """Emit completion only after the final post-mask exporter accepts a root."""

    def __init__(self, span_processor: NeatlogsSpanProcessor, tracer=None):
        self._span_processor = span_processor
        self._tracer = tracer
        self._closed = False
        self._defer_markers = False
        self._deferred_roots: list[ReadableSpan] = []
        self._lock = threading.RLock()
        self._span_processor.enable_completion_coordination()

    def on_start(self, span: Span, parent_context: Optional[Context] = None) -> None:
        return None

    def on_end(self, span: ReadableSpan) -> None:
        self._span_processor.mark_downstream_complete(span)

    def accept_exported_root(self, span: ReadableSpan) -> None:
        if self._closed or span.name == "neatlogs.trace.complete" or span.parent:
            return
        if not self._span_processor.consume_completion_eligibility(span):
            return
        with self._lock:
            if self._defer_markers:
                self._deferred_roots.append(span)
            else:
                self._emit(span)

    def reject_exported_root(self, span: ReadableSpan) -> None:
        if is_http_span(span):
            from ..datasets._recording import notify_export

            notify_export(self._span_processor, span, accepted=False)
        if span.name != "neatlogs.trace.complete" and not span.parent:
            self._span_processor.consume_completion_eligibility(span)

    def begin_shutdown(self) -> None:
        with self._lock:
            self._defer_markers = True

    def emit_deferred(self) -> None:
        with self._lock:
            roots = self._deferred_roots
            self._deferred_roots = []
            self._defer_markers = False
        for span in roots:
            self._emit(span)

    def _emit(self, span: ReadableSpan) -> None:
        resource_attrs: dict[str, Any] = {}
        if span.resource and span.resource.attributes:
            resource_attrs.update(span.resource.attributes)
        self._span_processor._emit_completion_marker(
            span,
            format(span.context.trace_id, "032x"),
            resource_attrs,
            self._tracer,
        )

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            self._deferred_roots = []

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True
