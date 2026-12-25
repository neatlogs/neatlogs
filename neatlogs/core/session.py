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
from collections.abc import Mapping, MutableMapping
from contextlib import nullcontext
from typing import Any, Optional

logger = logging.getLogger(__name__)

SESSION_ID_KEY = "neatlogs.session.id"
SESSION_NAME_KEY = "neatlogs.session.name"
SESSION_PARENT_ID_KEY = "neatlogs.session.parent_id"

_MAX_SESSION_NAME_LEN = 255
# Single-pass pre-collapse scan limits: skip leading whitespace/controls up to
# _MAX_RAW_SCAN_LEN raw code points and collect up to _MAX_CLEANED_SCAN_LEN
# cleaned code points before secret scrubbing, with bounded mid-token
# continuation so secrets straddling the scan ceiling are never split into
# unredacted fragments while adversarial multi-megabyte inputs stay strictly O(N).
_MAX_RAW_SCAN_LEN = 65_536
_MAX_CLEANED_SCAN_LEN = 1024
_MAX_TOKEN_CONTINUATION_CLEANED = 512
_MAX_TOKEN_CONTINUATION_RAW = 4096

# Zero-width format characters (soft hyphen, ZWSP/ZWNJ/ZWJ, WJ, BOM) and all 12
# Unicode Bidi formatting controls are stripped completely (not replaced with
# spaces) so they cannot conceal or split secret tokens.
_STRIPPED_FORMAT_CHARS = frozenset(
    {
        "\u00ad",
        "\u061c",
        "\u200b",
        "\u200c",
        "\u200d",
        "\u200e",
        "\u200f",
        "\u202a",
        "\u202b",
        "\u202c",
        "\u202d",
        "\u202e",
        "\u2060",
        "\u2066",
        "\u2067",
        "\u2068",
        "\u2069",
        "\ufeff",
    }
)
# C-speed bounded skip for leading whitespace, controls, lone surrogates, and
# stripped format chars (identical to the loop's empty-`out` skip condition).
_LEADING_SKIP_RE = re.compile(
    r"[\x00-\x20\x7f-\x9f\ud800-\udfff\s"
    + "".join(re.escape(ch) for ch in sorted(_STRIPPED_FORMAT_CHARS))
    + r"]+"
)

_WHITESPACE_RE = re.compile(r"\s+")
# Linear-time PEM private-key banner detector:
# - Alternative 1 matches a complete PEM private-key header (allowing single
#   hyphens inside the label, never crossing "--").
# - Alternative 2 matches a truncated PEM private-key header lacking closing dashes.
_PEM_BEGIN_RE = re.compile(
    r"-----BEGIN (?P<label>(?:[A-Z0-9 ]|-(?!-)){0,48}PRIVATE KEY(?:(?:[A-Z0-9 ]|-(?!-)){0,24})?)-----"
    r"|-----BEGIN (?:[A-Z0-9 ]|-(?!-)){0,48}PRIVATE"
)
_SECRET_TOKEN_RE = re.compile(
    "|".join(
        [
            r"(?<![A-Za-z0-9])(?i:Bearer)\s+[A-Za-z0-9._~+/=-]{16,}",
            r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}(?:\.[A-Za-z0-9_-]*)?",
            r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}",
            r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{16,}",
            r"(?<![A-Za-z0-9])(?:nli|nlsa|nloa|nlor|nldc|nlpk|nlac|nlw)_[A-Za-z0-9_-]{12,}",
            r"(?<![A-Za-z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}",
            r"(?<![A-Za-z0-9])github_pat_[A-Za-z0-9_]{20,}",
            r"(?<![A-Za-z0-9])gh[pousr]_[A-Za-z0-9]{20,}",
            r"(?<![A-Za-z0-9])xox[baprs]-[A-Za-z0-9-]{10,}",
        ]
    )
)
# Single-token uncompleted JWT/JWE prefix detector used when the linear
# pre-collapse scan hits its bounded continuation cap mid-token at index 0
# before seeing the closing segment separator(s).
_UNCOMPLETED_JWT_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9_-])eyJ(?:[A-Za-z0-9_-]{100,}|[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{100,})"
    r"(?:\.[A-Za-z0-9_-]*)*$"
)


def _scan_and_collapse_session_name(text: str) -> str:
    """Single-pass linear pre-collapse scan before secret scrubbing.

    Strips lone UTF-16 surrogates, non-whitespace ASCII/C1 controls, Unicode
    Bidi controls, and zero-width format characters while collapsing whitespace
    runs (including ``\\t``, ``\\n``, ``\\r``, ``\\v``, ``\\f``, ``' '``,
    ``U+0085``, and Unicode spaces) to single ASCII spaces on the fly.
    """
    n = len(text)
    raw_limit = min(n, _MAX_RAW_SCAN_LEN)
    leading = _LEADING_SKIP_RE.match(text, 0, raw_limit)
    i = leading.end() if leading is not None else 0
    if i >= raw_limit:
        return ""
    out: list[str] = []
    pending_space = False
    in_token = False
    token_start = 0
    stripped_format = _STRIPPED_FORMAT_CHARS

    while i < raw_limit:
        ch = text[i]
        i += 1
        cp = ord(ch)
        if cp < 0x20:
            if cp <= 0x08 or cp >= 0x0E:
                continue
            if out:
                pending_space = True
            in_token = False
            continue
        if cp == 0x20:
            if out:
                pending_space = True
            in_token = False
            continue
        if cp >= 0x7F:
            if cp <= 0x9F:
                if cp == 0x85:
                    if out:
                        pending_space = True
                    in_token = False
                continue
            if 0xD800 <= cp <= 0xDFFF or ch in stripped_format:
                continue
            if ch.isspace():
                if out:
                    pending_space = True
                in_token = False
                continue

        if pending_space:
            if len(out) + 1 >= _MAX_CLEANED_SCAN_LEN:
                break
            out.append(" ")
            pending_space = False
            token_start = len(out)
        elif not in_token:
            token_start = len(out)
        in_token = True
        out.append(ch)
        if len(out) >= _MAX_CLEANED_SCAN_LEN:
            break

    # Bounded mid-token continuation when the primary scan ended inside a token
    # before reaching end-of-string.
    if in_token and i < n:
        cont_cleaned_limit = len(out) + _MAX_TOKEN_CONTINUATION_CLEANED
        cont_raw_limit = min(n, i + _MAX_TOKEN_CONTINUATION_RAW)
        token_completed = False
        hit_cleaned_cap = False

        while i < cont_raw_limit:
            ch = text[i]
            i += 1
            cp = ord(ch)
            if cp < 0x20:
                if cp <= 0x08 or cp >= 0x0E:
                    continue
                token_completed = True
                break
            if cp == 0x20:
                token_completed = True
                break
            if cp >= 0x7F:
                if cp <= 0x9F:
                    if cp == 0x85:
                        token_completed = True
                        break
                    continue
                if 0xD800 <= cp <= 0xDFFF or ch in stripped_format:
                    continue
                if ch.isspace():
                    token_completed = True
                    break

            if len(out) >= cont_cleaned_limit:
                hit_cleaned_cap = True
                break
            out.append(ch)
        else:
            if i == n:
                token_completed = True

        if not token_completed:
            if token_start > 0:
                del out[token_start:]
                while out and out[-1] == " ":
                    out.pop()
            elif not hit_cleaned_cap:
                # Exhausted raw continuation on a single token stuffed with
                # stripped control chars before hitting the cleaned cap.
                return ""
            else:
                token = "".join(out)
                if "eyJ" in token:
                    return _UNCOMPLETED_JWT_PREFIX_RE.sub("[REDACTED]", token)
                return token

    return "".join(out)


def _redact_pem_private_keys(text: str) -> str:
    """Redact closed, unclosed, and truncated PEM private keys in linear O(N) time."""
    if "-----BEGIN " not in text:
        return text

    parts: list[str] = []
    pos = 0
    length = len(text)

    while pos < length:
        match = _PEM_BEGIN_RE.search(text, pos)
        if match is None:
            parts.append(text[pos:])
            break

        parts.append(text[pos : match.start()])
        parts.append("[REDACTED]")

        label = match.group("label")
        if label is None:
            # Truncated PEM private-key header: redact through end-of-string.
            pos = length
            break

        end_marker = f"-----END {label}-----"
        end_idx = text.find(end_marker, match.end())
        if end_idx == -1:
            # Unclosed PEM block (including short base64 or RFC 1421 headers):
            # redact through end-of-string so zero key material leaks.
            pos = length
            break

        pos = end_idx + len(end_marker)

    return "".join(parts)


def sanitize_session_name(value: Optional[Any]) -> Optional[str]:
    """Sanitize a session title fail-open (never raises into caller code).

    Strips lone surrogates, ASCII/C1/Unicode Bidi/zero-width control characters,
    collapses internal whitespace to single spaces and trims, redacts
    high-confidence secret tokens with ``"[REDACTED]"``, and caps length to 255
    Unicode code points. Returns ``None`` when the input is ``None``, empty
    after cleaning, or cannot be coerced to a string.
    """
    if value is None:
        return None
    try:
        text = value if isinstance(value, str) else str(value)
        if not text:
            return None
        text = _scan_and_collapse_session_name(text)
        if not text:
            return None
        text = _redact_pem_private_keys(text)
        text = _SECRET_TOKEN_RE.sub("[REDACTED]", text)
        text = _WHITESPACE_RE.sub(" ", text).strip()
        if len(text) > _MAX_SESSION_NAME_LEN:
            text = text[:_MAX_SESSION_NAME_LEN].strip()
        return text or None
    except Exception:
        return None


def _normalize_parent_session_id(value: Any) -> str:
    """Coerce and trim a session/parent identifier fail-open, stripping lone surrogates."""
    if value is None:
        return ""
    try:
        cleaned = str(value).strip()
    except Exception:
        return ""
    if not cleaned:
        return ""
    try:
        cleaned.encode("utf-8")
    except UnicodeEncodeError:
        cleaned = "".join(ch for ch in cleaned if not (0xD800 <= ord(ch) <= 0xDFFF)).strip()
    return cleaned


def sanitize_session_snapshot(snapshot: MutableMapping[str, Any], *, is_root: bool) -> bool:
    """Enforce session name/parent invariants on an export snapshot fail-open.

    Fast-paths in O(1) when neither ``neatlogs.session.name`` nor
    ``neatlogs.session.parent_id`` is present in ``snapshot["attributes"]``.
    Preserves ``neatlogs.session.id`` on non-root spans for framework
    integrations (Agno, Google ADK, OpenInference ``session.id`` mapping).
    Returns ``True`` iff ``snapshot["attributes"]`` was modified.
    """
    try:
        if not isinstance(snapshot, Mapping):
            return False
        attributes = snapshot.get("attributes")
        if not isinstance(attributes, MutableMapping):
            return False
        has_name = SESSION_NAME_KEY in attributes
        has_parent = SESSION_PARENT_ID_KEY in attributes
        if not has_name and not has_parent:
            return False
    except Exception:
        return False

    changed = False
    if not is_root:
        if has_name:
            try:
                attributes.pop(SESSION_NAME_KEY, None)
                changed = True
            except Exception:
                pass
        if has_parent:
            try:
                attributes.pop(SESSION_PARENT_ID_KEY, None)
                changed = True
            except Exception:
                pass
        return changed

    if has_name:
        try:
            raw_name = attributes[SESSION_NAME_KEY]
            cleaned = sanitize_session_name(raw_name)
            if cleaned:
                if type(raw_name) is not str or raw_name != cleaned:
                    attributes[SESSION_NAME_KEY] = cleaned
                    changed = True
            else:
                attributes.pop(SESSION_NAME_KEY, None)
                changed = True
        except Exception:
            try:
                attributes.pop(SESSION_NAME_KEY, None)
                changed = True
            except Exception:
                pass

    if has_parent:
        try:
            raw_parent = attributes[SESSION_PARENT_ID_KEY]
            parent_str = _normalize_parent_session_id(raw_parent)
            sid_str = ""
            try:
                raw_sid = attributes.get(SESSION_ID_KEY)
                if raw_sid is not None:
                    sid_str = _normalize_parent_session_id(raw_sid)
            except Exception:
                sid_str = ""
            if not parent_str or (sid_str and parent_str == sid_str):
                attributes.pop(SESSION_PARENT_ID_KEY, None)
                changed = True
            elif type(raw_parent) is not str or raw_parent != parent_str:
                attributes[SESSION_PARENT_ID_KEY] = parent_str
                changed = True
        except Exception:
            try:
                attributes.pop(SESSION_PARENT_ID_KEY, None)
                changed = True
            except Exception:
                pass

    return changed


def _delete_span_attribute_fail_open(span: Any, key: str) -> None:
    """Best-effort removal of a pre-stamped attribute from a live span.

    Handles both OpenTelemetry Python SDK ``Span._attributes`` (synchronized
    under ``span._lock``) and custom dict-backed test spans, never raising if
    the span is ended, immutable, or non-recording.
    """
    try:
        lock = getattr(span, "_lock", None)
        cm = (
            lock
            if lock is not None and hasattr(lock, "__enter__") and hasattr(lock, "__exit__")
            else nullcontext()
        )
        with cm:
            if getattr(span, "_end_time", None) is not None:
                return
            attrs = getattr(span, "_attributes", None)
            if attrs is None:
                attrs = getattr(span, "attributes", None)
            if attrs is None or getattr(attrs, "_immutable", False):
                return
            if isinstance(attrs, MutableMapping) or hasattr(attrs, "pop"):
                attrs.pop(key, None)
    except Exception:
        pass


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
    auto-root ``wrap()``). When ``is_root`` is False or the span already carries
    a non-``None`` OpenTelemetry ``parent``, any provided values are ignored —
    the backend reads session metadata from the root span and rolls it up to the
    trace and its session.

    Falls back per field to the ``identify()`` context when no explicit value
    is given — except when an explicit per-call ``session_id`` differs from the
    active ``identify()`` ``session_id``, in which case outer ``session_name``
    and ``parent_session_id`` are NOT inherited (and any values pre-stamped by
    ``NeatlogsSpanProcessor.on_start`` are cleared fail-open).
    """
    has_parent = False
    try:
        has_parent = getattr(span, "parent", None) is not None
    except Exception:
        has_parent = False

    if not is_root or has_parent:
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

    active_session_id = current_session_id()
    per_call_session_changed = False
    try:
        per_call_session_changed = bool(session_id) and session_id != active_session_id
    except Exception:
        per_call_session_changed = False

    resolved_sid_str = ""
    try:
        resolved_session_id = session_id or active_session_id
        if resolved_session_id:
            sid_text = str(resolved_session_id)
            resolved_sid_str = _normalize_parent_session_id(sid_text)
            span.set_attribute(SESSION_ID_KEY, sid_text)
    except Exception:
        pass

    try:
        if session_name is not None:
            resolved_session_name = session_name
        elif per_call_session_changed:
            resolved_session_name = None
        else:
            resolved_session_name = current_session_name()
        sanitized_name = sanitize_session_name(resolved_session_name)
        if sanitized_name:
            span.set_attribute(SESSION_NAME_KEY, sanitized_name)
        elif per_call_session_changed or session_name is not None:
            _delete_span_attribute_fail_open(span, SESSION_NAME_KEY)
    except Exception:
        pass

    try:
        if parent_session_id is not None:
            resolved_parent_session_id = parent_session_id
        elif per_call_session_changed:
            resolved_parent_session_id = None
        else:
            resolved_parent_session_id = current_parent_session_id()
        parent_str = _normalize_parent_session_id(resolved_parent_session_id)
        if parent_str and resolved_sid_str and parent_str == resolved_sid_str:
            parent_str = ""
            _delete_span_attribute_fail_open(span, SESSION_PARENT_ID_KEY)
        elif parent_str:
            span.set_attribute(SESSION_PARENT_ID_KEY, parent_str)
        elif per_call_session_changed or parent_session_id is not None:
            _delete_span_attribute_fail_open(span, SESSION_PARENT_ID_KEY)
    except Exception:
        pass
