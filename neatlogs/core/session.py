"""
Session identity.

A *session* is one conversation / thread / journey — it groups the multiple
traces of a multi-turn interaction (one turn = one trace). Identity is declared
once at a trace boundary — ``identify()``, ``trace()`` (per-turn), or
``@span`` (per WORKFLOW root) — via ``session_id``, ``session_name``, and
``parent_session_id``. The SDK stamps only the trace's root span; the backend
rolls the values up to group and label the traces of a session together.

For single-turn workflows a session maps 1:1 to a trace: when no session is
declared the backend backfills ``session_id = trace_id``.

Canonical span attributes:
    ``neatlogs.session.id`` — the session identifier (string)
    ``neatlogs.session.name`` — human-readable session title (sanitized string, <= 255 code points)
    ``neatlogs.session.parent_id`` — optional parent session identifier for subagent/child sessions
"""

import logging
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)

SESSION_ID_KEY = "neatlogs.session.id"
SESSION_NAME_KEY = "neatlogs.session.name"
SESSION_PARENT_ID_KEY = "neatlogs.session.parent_id"

_MAX_SESSION_NAME_LEN = 255
# Pre-bound raw input before running regexes so adversarial multi-megabyte strings
# execute in strictly bounded linear time, while still allowing secrets straddling
# the 255-code-point boundary (e.g. a JWT or API key starting near index 245) to
# be completely detected and redacted before final 255-code-point truncation.
_MAX_RAW_SESSION_NAME_LEN = 4096

# Strip non-whitespace ASCII controls (\x00-\x08, \x0e-\x1f, \x7f), C1 controls
# (\x80-\x9f), and Unicode Bidi formatting controls (\u061c, \u200e-\u200f,
# \u202a-\u202e, \u2066-\u2069). ASCII whitespace controls (\t, \n, \v, \f, \r)
# are collapsed to single ASCII spaces by _WHITESPACE_RE so multi-line titles
# remain readable while guaranteeing zero control characters survive.
_CONTROL_AND_BIDI_RE = re.compile(
    r"[\x00-\x08\x0e-\x1f\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]"
)
_WHITESPACE_RE = re.compile(r"\s+")
_SECRET_TOKEN_RE = re.compile(
    "|".join(
        [
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----(?:.*?-----END [A-Z0-9 ]*PRIVATE KEY-----|\s+[A-Za-z0-9+/=]{24,}(?:\s+[A-Za-z0-9+/=]{24,})*)?",
            r"(?<![A-Za-z0-9])(?i:Bearer)\s+[A-Za-z0-9._~+/=-]{16,}",
            r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}",
            r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{16,}",
            r"(?<![A-Za-z0-9])(?:nli|nlsa|nloa|nlor|nldc|nlpk|nlac|nlw)_[A-Za-z0-9_-]{12,}",
            r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}",
            r"(?<![A-Za-z0-9])gh[pousr]_[A-Za-z0-9]{20,}",
        ]
    )
)


def sanitize_session_name(value: Optional[Any]) -> Optional[str]:
    """Sanitize a session title fail-open (never raises into caller code).

    Strips ASCII/C1/Unicode Bidi control characters, collapses internal
    whitespace to single spaces and trims, redacts high-confidence secret
    tokens with ``"[REDACTED]"``, and caps length to 255 Unicode code points.
    Returns ``None`` when the input is ``None``, empty after cleaning, or
    cannot be coerced to a string.
    """
    if value is None:
        return None
    try:
        text = value if isinstance(value, str) else str(value)
        if not text:
            return None
        # Bound raw input BEFORE regex execution for guaranteed bounded time.
        if len(text) > _MAX_RAW_SESSION_NAME_LEN:
            text = text[:_MAX_RAW_SESSION_NAME_LEN]
        text = _CONTROL_AND_BIDI_RE.sub("", text)
        text = _WHITESPACE_RE.sub(" ", text).strip()
        if not text:
            return None
        text = _SECRET_TOKEN_RE.sub("[REDACTED]", text)
        text = _WHITESPACE_RE.sub(" ", text).strip()
        if len(text) > _MAX_SESSION_NAME_LEN:
            text = text[:_MAX_SESSION_NAME_LEN].rstrip()
        return text or None
    except Exception:
        return None


def apply_session_attributes(
    span: Any,
    session_id: Optional[str] = None,
    is_root: bool = True,
    session_name: Optional[str] = None,
    parent_session_id: Optional[str] = None,
) -> None:
    """Stamp session identity attributes onto a ROOT span (best-effort).

    Session identity belongs to the trace as a whole, so it is only stamped on
    the trace's root span (any span kind, created via ``trace()`` / ``@span`` /
    auto-root ``wrap()``). When ``is_root`` is False the span is a child and
    any provided values are ignored — the backend reads session metadata from
    the root span and rolls it up to the trace and its session.

    Falls back per field to the ``identify()`` context when no explicit value
    is given — this is how wrapper-only code (whose root is an auto-root) gets
    session metadata without a user-controlled root.
    """
    if not is_root:
        try:
            if session_id is not None or session_name is not None or parent_session_id is not None:
                logger.debug(
                    "[session] Ignoring session attributes on a non-root span — "
                    "declare them on the trace root (top-level trace()/@span) or identify()."
                )
        except Exception:
            pass
        return

    from .identity import (
        current_parent_session_id,
        current_session_id,
        current_session_name,
    )

    try:
        resolved_session_id = session_id or current_session_id()
        if resolved_session_id:
            span.set_attribute(SESSION_ID_KEY, str(resolved_session_id))
    except Exception:
        pass

    try:
        resolved_session_name = session_name if session_name is not None else current_session_name()
        sanitized_name = sanitize_session_name(resolved_session_name)
        if sanitized_name:
            span.set_attribute(SESSION_NAME_KEY, sanitized_name)
    except Exception:
        pass

    try:
        resolved_parent_session_id = parent_session_id or current_parent_session_id()
        if resolved_parent_session_id:
            parent_str = str(resolved_parent_session_id).strip()
            if parent_str:
                span.set_attribute(SESSION_PARENT_ID_KEY, parent_str)
    except Exception:
        pass
