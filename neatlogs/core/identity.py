"""
Request-scoped session & end-user identity.

Session and end-user identity are PER-REQUEST, not process-global, so they are
never set on ``init()``. The primary way to set them is at the trace root
(``trace(session_id=...)`` / ``@span(session_id=...)``). For code that only uses
``wrap()`` — where the trace root is created internally by the wrapper and the
caller has no root to put arguments on — use the ``identify()`` context manager:

    with neatlogs.identify(session_id="chat_123", end_user_id="user_456",
                           end_user_metadata={"plan": "pro"}):
        wrapped_client.chat.completions.create(...)   # auto-root reads this

Resolution at the trace root (per field): explicit per-call argument wins, then
the ``identify()`` context, then nothing. Identity is stamped on the ROOT span
only; the backend rolls it up to the trace and its session.

Backed by ``contextvars`` so it propagates across async tasks (and threads via
``contextvars.copy_context()``), exactly like OpenTelemetry's own context.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Iterator, Optional

from .session import _normalize_parent_session_id, sanitize_session_name

_session_id: ContextVar[Optional[str]] = ContextVar("neatlogs.session_id", default=None)
_session_name: ContextVar[Optional[str]] = ContextVar("neatlogs.session_name", default=None)
_parent_session_id: ContextVar[Optional[str]] = ContextVar(
    "neatlogs.parent_session_id", default=None
)
_end_user_id: ContextVar[Optional[str]] = ContextVar("neatlogs.end_user_id", default=None)
_end_user_metadata: ContextVar[Optional[Dict[str, Any]]] = ContextVar(
    "neatlogs.end_user_metadata", default=None
)


def current_session_id() -> Optional[str]:
    return _session_id.get()


def current_session_name() -> Optional[str]:
    return _session_name.get()


def current_parent_session_id() -> Optional[str]:
    return _parent_session_id.get()


def current_end_user_id() -> Optional[str]:
    return _end_user_id.get()


def current_end_user_metadata() -> Optional[Dict[str, Any]]:
    return _end_user_metadata.get()


@contextmanager
def identify(
    session_id: Optional[str] = None,
    end_user_id: Optional[str] = None,
    end_user_metadata: Optional[Dict[str, Any]] = None,
    session_name: Optional[str] = None,
    parent_session_id: Optional[str] = None,
) -> Iterator[None]:
    """Bind session / end-user identity for the enclosed block.

    Only non-None values are set, so nested ``identify()`` calls override one
    field without clearing the others — with one intentional exception: when a
    nested ``identify()`` switches to a different ``session_id`` without
    passing ``session_name`` or ``parent_session_id``, those fields are reset
    to ``None`` for the duration of the nested block so a child/subagent
    session never silently inherits its parent's title or parent linkage.
    Non-``None`` ``session_name`` values are normalized via
    ``sanitize_session_name()`` and non-``None`` ``parent_session_id`` values
    are trimmed (suppressing self-parenting when equal to the effective
    ``session_id``). Restores all previous values on exit.
    """
    tokens = []
    previous_session_id = _session_id.get()
    try:
        session_changed = session_id is not None and session_id != previous_session_id
    except Exception:
        session_changed = False
    effective_session_id = session_id if session_id is not None else previous_session_id
    effective_sid_str = _normalize_parent_session_id(effective_session_id)
    if session_id is not None:
        tokens.append((_session_id, _session_id.set(session_id)))
    if session_name is not None:
        tokens.append((_session_name, _session_name.set(sanitize_session_name(session_name))))
    elif session_changed:
        tokens.append((_session_name, _session_name.set(None)))
    if parent_session_id is not None:
        cleaned_parent: Optional[str] = _normalize_parent_session_id(parent_session_id) or None
        if cleaned_parent and effective_sid_str and cleaned_parent == effective_sid_str:
            cleaned_parent = None
        tokens.append((_parent_session_id, _parent_session_id.set(cleaned_parent)))
    elif session_changed:
        tokens.append((_parent_session_id, _parent_session_id.set(None)))
    if end_user_id is not None:
        tokens.append((_end_user_id, _end_user_id.set(end_user_id)))
    if end_user_metadata is not None:
        tokens.append((_end_user_metadata, _end_user_metadata.set(end_user_metadata)))
    try:
        yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)
