"""
Context managers for manual span creation.
"""

import sys
from contextlib import contextmanager
from functools import wraps
from typing import Any, Callable, Dict, Optional, Union

from opentelemetry import trace as otel_trace

from ..errors import NeatlogsConfigurationError
from .code_location import (
    FILE_PATH,
    FILE_REVISION,
    capture_enabled,
    register_user_source,
    source_file_attributes,
)


def _with_code_location(create_context):
    @wraps(create_context)
    def wrapper(*args, **kwargs):
        if not capture_enabled():
            return create_context(*args, **kwargs)
        try:
            caller = sys._getframe(1)
            code = caller.f_code
            register_user_source(code.co_filename)
            attributes = {
                **source_file_attributes(code.co_filename),
                "code.line.number": caller.f_lineno,
                "code.function.name": getattr(code, "co_qualname", code.co_name),
                "code.namespace": caller.f_globals.get("__name__"),
            }
        except Exception:
            # A host audit hook can deny frame inspection. Source capture is optional.
            attributes = {}

        if FILE_PATH in kwargs or f"neatlogs.{FILE_PATH}" in kwargs:
            attributes.pop(FILE_REVISION, None)
        for key, value in attributes.items():
            if value is not None and f"neatlogs.{key}" not in kwargs:
                kwargs.setdefault(key, value)
        return create_context(*args, **kwargs)

    return wrapper


def _reject_http_span_kind(kind: Any, attributes: Dict[str, Any]) -> None:
    candidates = (
        kind,
        attributes.get("neatlogs.span.kind"),
        attributes.get("openinference.span.kind"),
    )
    if any(str(value or "").strip().upper() == "HTTP" for value in candidates):
        raise NeatlogsConfigurationError(
            "HTTP spans are not supported. Trace the semantic LLM, TOOL, "
            "RETRIEVER, or other AI operation instead."
        )


# Capture the call to trace(), before contextlib enters the generator.
@_with_code_location
@contextmanager
def trace(
    name: str,
    kind: Optional[str] = None,
    system_prompt_template: Optional[Union[str, "SystemPromptTemplate"]] = None,
    system_prompt_variables: Optional[Dict[str, Any]] = None,
    user_prompt_template: Optional[Union[str, "UserPromptTemplate"]] = None,
    user_prompt_variables: Optional[Dict[str, Any]] = None,
    prompt_template: Optional[Union[str, "SystemPromptTemplate"]] = None,
    prompt_variables: Optional[Dict[str, Any]] = None,
    version: Optional[str] = None,
    capture_stdout: bool = False,
    mask: Optional[Callable] = None,
    session_id: Optional[str] = None,
    end_user_id: Optional[str] = None,
    end_user_metadata: Optional[Dict[str, Any]] = None,
    session_name: Optional[str] = None,
    parent_session_id: Optional[str] = None,
    prompt_version: Optional[str] = None,
    checkpoint_id: Optional[str] = None,
    **attributes,
):
    """
    Context manager for prompt tracking and session management.

    Records the call site's code location. Explicit source attributes take precedence.

    IMPORTANT: This is NOT required for basic tracing!
    - Framework code (LangChain, OpenAI, etc.) is auto-instrumented
    - Custom code should use @span(kind="...") decorator

    Use trace() ONLY for:
    1. Prompt template tracking (captures template + variables for versioning)
    2. Multi-turn session management (groups turns within a session)
    3. Grouping multiple top-level operations in main()

    **When NOT to use trace():**
    - Don't wrap a single @span(kind="WORKFLOW") call - it's already traced!
    - Don't use for custom functions - use @span(kind="...") decorator instead
    - Don't use just to "create a span" - auto-instrumentation handles that

    **Session-Aware Trace Creation:**
    - If `session_id` is set in init() AND no active parent span exists,
      this creates a NEW root trace (for multi-turn conversations).
    - Otherwise, creates a normal child span within the existing trace.

    Args:
        name: Span name
        kind: OpenInference span kind (rarely needed - auto-inferred)
        system_prompt_template: SystemPromptTemplate object for system prompt versioning
        system_prompt_variables: Dict of system prompt variables (legacy string templates only)
        user_prompt_template: UserPromptTemplate object for user/human prompt versioning
        user_prompt_variables: Dict of user prompt variables (legacy string templates only)
        prompt_template: Deprecated alias for ``system_prompt_template``. Kept for
            backward compat; new code should use ``system_prompt_template``.
        prompt_variables: Deprecated alias for ``system_prompt_variables``.
        version: Optional version identifier
        session_id: Session identifier for grouping multi-turn traces.
        session_name: Optional human-readable session title (sanitized, root-only).
        parent_session_id: Optional parent session identifier for child/subagent sessions (root-only).
        end_user_id: Identifier of the END-USER this trace belongs to — i.e. the
            user of your application, not the operator running the SDK. One
            end-user per trace; the backend rolls this up to the trace and its
            session for filtering/analytics. Distinct from init(user_id=...).
        end_user_metadata: Optional dict of arbitrary end-user fields
            (e.g. {"plan": "pro", "email": "a@b.com"}), stored as JSON on the trace.
        prompt_version: Optional prompt version identifier (``neatlogs.prompt.version``).
        checkpoint_id: Optional checkpoint identifier for backtracking (``neatlogs.checkpoint.id``).
        **attributes: Additional attributes to set on the span

    Examples:

        Use Case 1: Prompt template tracking (inside your function):

        >>> template = SystemPromptTemplate([{"role": "user", "content": "{{query}}"}])
        >>>
        >>> @span(kind="AGENT")
        >>> def my_agent(query: str):
        ...     with trace(name="prompt", system_prompt_template=template):
        ...         messages = template.compile(query=query)  # Compile ONCE
        ...         response = llm.create(messages=messages)   # No duplication!
        ...     return response

        Use Case 2: Multi-turn sessions:

        >>> neatlogs.init(api_key="...", session_id="user-123")
        >>>
        >>> with trace(name="turn_1"):  # New root trace (same session)
        ...     agent.run("Hello")
        >>>
        >>> with trace(name="turn_2"):  # New root trace (same session)
        ...     agent.run("Tell me more")

        Use Case 3: Grouping multiple operations in main:

        >>> def main():
        ...     with trace(name="pipeline"):  # Groups multiple steps
        ...         step1()  # @span(kind="CHAIN")
        ...         step2()  # @span(kind="CHAIN")
        ...         step3()  # @span(kind="AGENT")

        What NOT to do:

        >>> @span(kind="WORKFLOW")
        >>> def my_workflow():
        ...     pass
        >>>
        >>> # ❌ WRONG: Redundant wrapper!
        >>> with trace(name="main"):
        ...     my_workflow()  # Already traced by @span decorator
        >>>
        >>> # ✅ CORRECT: Just call it
        >>> my_workflow()
    """
    _reject_http_span_kind(kind, attributes)

    import json
    import logging

    from opentelemetry.context import Context, attach, detach, get_current, set_value

    from ..init import get_session_config
    from ..prompt.template import (
        PromptContext,
        SystemPromptTemplate,
        UserPromptContext,
        UserPromptTemplate,
    )
    from .end_user import apply_end_user_attributes
    from .session import apply_session_attributes

    logger = logging.getLogger(__name__)
    # Resolve from the NEATLOGS provider (not the OTel global) so trace() spans
    # never export into a co-tenant's pipeline (e.g. the user's Langfuse provider)
    # in isolated mode.
    from .._wrap_utils import (
        _neatlogs_root_kwargs,
        _resolve_root_workflow_name,
        _should_auto_root,
        apply_wrap_context_attributes,
        attach_as_current,
    )
    from .._wrap_utils import detach as _nl_detach
    from .._wrap_utils import (
        get_internal_tracer,
    )

    tracer = get_internal_tracer(__name__)

    # Resolve canonical kwargs. `system_prompt_template` / `system_prompt_variables`
    # are the canonical names; `prompt_template` / `prompt_variables` are kept as
    # deprecated aliases for backward compat. If both are supplied, the canonical
    # (system_*) name wins.
    if system_prompt_template is not None:
        prompt_template = system_prompt_template
    if system_prompt_variables is not None:
        prompt_variables = system_prompt_variables

    from .identity import current_end_user_id, current_end_user_metadata

    session_config = get_session_config()
    user_id = session_config.get("user_id")
    # Identity resolution (per field): explicit per-call arg > identify() context.
    # init() no longer carries session/end-user identity. Session fields fall back
    # inside apply_session_attributes() only on root spans.
    end_user_id = end_user_id or current_end_user_id()
    end_user_metadata = end_user_metadata or current_end_user_metadata()
    # Only a NEATLOGS span counts as an active trace to nest under. A foreign span
    # (a user's own OTel/Langfuse tracer active in-process) must not be treated as
    # a parent — nesting under it dangles our trace off a parent the backend never
    # receives (no root → never finalizes). _has_active_recording_parent() ignores
    # foreign spans; when only a foreign span is active we treat this as a root.
    from .._wrap_utils import _has_active_recording_parent

    is_in_active_trace = _has_active_recording_parent()

    template_string = None
    is_prompt_template_obj = False

    if prompt_template is not None:
        if isinstance(prompt_template, SystemPromptTemplate):
            is_prompt_template_obj = True
            template_string = str(prompt_template.template)
            logger.debug(
                f"[trace] Using SystemPromptTemplate object with variables: {prompt_template.variables}"
            )
        else:
            template_string = prompt_template

    user_template_string = None
    is_user_prompt_template_obj = False

    if user_prompt_template is not None:
        if isinstance(user_prompt_template, UserPromptTemplate):
            is_user_prompt_template_obj = True
            user_template_string = str(user_prompt_template.template)
            logger.debug(
                f"[trace] Using UserPromptTemplate object with variables: {user_prompt_template.variables}"
            )
        else:
            user_template_string = user_prompt_template

    # Mode-aware PARENT context for the trace() span. Never a FOREIGN parent: in
    # DEFAULT mode a neatlogs parent lives on the current-span (get_current()); in
    # ISOLATED mode it's threaded on the private key, so _neatlogs_root_kwargs()
    # returns a context rooted at the neatlogs parent (or empty). When there is no
    # neatlogs parent, an empty context makes the span a true neatlogs root.
    if is_in_active_trace:
        explicit_ctx = _neatlogs_root_kwargs().get("context")
        parent_ctx = explicit_ctx if explicit_ctx is not None else get_current()
    else:
        parent_ctx = Context()

    variables_json = json.dumps(prompt_variables, default=str) if prompt_variables else None
    user_variables_json = (
        json.dumps(user_prompt_variables, default=str) if user_prompt_variables else None
    )

    def _with_prompt_values(base):
        """Layer prompt-template metadata onto ``base`` so the nested auto-
        instrumented LLM span reads it from the active context."""
        c = base
        if variables_json:
            c = set_value("neatlogs.system_prompt_variables", variables_json, context=c)
        if template_string:
            c = set_value("neatlogs.system_prompt_template", template_string, context=c)
            c = set_value("neatlogs.system_prompt_key", name.strip(), context=c)
        if user_variables_json:
            c = set_value("neatlogs.user_prompt_variables", user_variables_json, context=c)
        if user_template_string:
            c = set_value("neatlogs.user_prompt_template", user_template_string, context=c)
        if version:
            c = set_value("neatlogs.prompt_version", version, context=c)
        return c

    # Keep prompt-template values ambient (nested LLM span reads them) WITHOUT
    # promoting any span to the global current-span — attach_as_current() decides,
    # per mode, whether to touch the global current-span.
    ambient_ctx = _with_prompt_values(get_current())
    parent_ctx = _with_prompt_values(parent_ctx)

    from .log import _CaptureStdoutContext

    is_root = not is_in_active_trace
    ctx_token = attach(ambient_ctx)
    stdout_ctx = _CaptureStdoutContext() if capture_stdout else None
    span_kind = kind or "CHAIN"
    auto_root = None
    auto_root_token = None
    if is_root and _should_auto_root(span_kind):
        auto_root = tracer.start_span(
            _resolve_root_workflow_name(),
            context=parent_ctx,
            attributes={"neatlogs.span.kind": "workflow", "neatlogs.auto_root": True},
        )
        apply_wrap_context_attributes(auto_root, is_root=True)
        apply_session_attributes(
            auto_root,
            session_id,
            is_root=True,
            session_name=session_name,
            parent_session_id=parent_session_id,
        )
        apply_end_user_attributes(auto_root, end_user_id, end_user_metadata, is_root=True)
        auto_root_token = attach_as_current(auto_root)
        parent_ctx = otel_trace.set_span_in_context(auto_root, parent_ctx)
    try:
        span = tracer.start_span(name, context=parent_ctx)
    except Exception:
        if auto_root_token is not None:
            _nl_detach(auto_root_token)
        if auto_root is not None:
            auto_root.end()
        detach(ctx_token)
        raise
    span_token = attach_as_current(span)
    try:
        logger.debug(f"[trace] Creating {'root' if is_root else 'child'} span '{name}'")
        _set_span_attributes(span, kind, template_string, prompt_variables, version, attributes)
        if prompt_version:
            span.set_attribute("neatlogs.prompt.version", str(prompt_version))
        if checkpoint_id:
            span.set_attribute("neatlogs.checkpoint.id", str(checkpoint_id)[:200])
        # Session/end-user belong to the trace root only.
        span_is_root = is_root and auto_root is None
        apply_session_attributes(
            span,
            session_id,
            is_root=span_is_root,
            session_name=session_name,
            parent_session_id=parent_session_id,
        )
        apply_end_user_attributes(span, end_user_id, end_user_metadata, is_root=span_is_root)
        if mask is not None:
            from .mask import register_mask

            span.set_attribute("neatlogs.mask_id", register_mask(mask))
        if stdout_ctx:
            stdout_ctx.__enter__()
        try:
            yield span
            _finalize_prompt_capture(
                span, is_prompt_template_obj, is_user_prompt_template_obj, logger
            )
        finally:
            if stdout_ctx:
                stdout_ctx.__exit__(None, None, None)
    finally:
        _nl_detach(span_token)
        try:
            span.end()
        finally:
            if auto_root_token is not None:
                _nl_detach(auto_root_token)
            if auto_root is not None:
                auto_root.end()
        if is_prompt_template_obj:
            PromptContext.clear()
        if is_user_prompt_template_obj:
            UserPromptContext.clear()
        detach(ctx_token)


def _set_span_attributes(span, kind, template_string, prompt_variables, version, attributes):
    """Helper to set span attributes."""

    span.set_attribute("neatlogs.internal", True)
    span_kind = kind if kind else "CHAIN"
    span.set_attribute("openinference.span.kind", span_kind)

    for key, value in attributes.items():
        span.set_attribute(key, value)


def _finalize_prompt_capture(span, is_prompt_template_obj, is_user_prompt_template_obj, logger):
    """Helper to finalize prompt variable capture after yield."""
    import json

    from ..prompt.template import PromptContext, UserPromptContext

    if is_prompt_template_obj:
        captured_vars = PromptContext.get_variables()
        if captured_vars:
            span.set_attribute(
                "llm.prompt_template_variables", json.dumps(captured_vars, default=str)
            )
            logger.debug(
                f"[trace] Auto-captured variables from PromptContext: {list(captured_vars.keys())}"
            )

    if is_user_prompt_template_obj:
        captured_user_vars = UserPromptContext.get_variables()
        if captured_user_vars:
            span.set_attribute(
                "llm.user_prompt_template_variables", json.dumps(captured_user_vars, default=str)
            )
            logger.debug(
                f"[trace] Auto-captured variables from UserPromptContext: {list(captured_user_vars.keys())}"
            )
