"""Default redaction of credentials in captured span content.

Span inputs and outputs are captured verbatim, so a key that a caller passes
through a decorated function, or returns from one, ends up in a trace. This
module rewrites well-known credential shapes and sensitive attribute names
before export. Users keep ``mask=`` for their own rules, and can turn this off
with ``init(redact_secrets=False)`` or ``NEATLOGS_REDACT_SECRETS=0``.
"""

from __future__ import annotations

import os
import re
from typing import Any, Mapping

REDACTION_MARKER = "[REDACTED:{}]"
DISABLE_ENV = "NEATLOGS_REDACT_SECRETS"

# Attribute names whose value is a credential. Matched case-insensitively on the
# whole key, or on a trailing segment such as "openai_api_key".
SECRET_KEY_PATTERN = re.compile(
    r"(?:^|[._-])(?:api[_-]?key|apikey|access[_-]?key|secret[_-]?key|client[_-]?secret|"
    r"secret|password|passwd|passphrase|authorization|auth[_-]?token|access[_-]?token|"
    r"refresh[_-]?token|private[_-]?key|credentials?|bearer)(?:$|[._-])",
    re.IGNORECASE,
)

# Attribute names that contain a sensitive word but carry numbers or metadata.
KEY_ALLOWLIST = re.compile(
    r"^(?:neatlogs\.llm\.token_count\.|neatlogs\.llm\.token\.|gen_ai\.usage\.|"
    r"neatlogs\.llm\.metrics\.|http\.request\.header_count$)",
    re.IGNORECASE,
)

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai", re.compile(r"sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}")),
    ("anthropic", re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}")),
    ("github", re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}")),
    ("github", re.compile(r"github_pat_[A-Za-z0-9_]{20,}")),
    ("aws", re.compile(r"(?:AKIA|ASIA)[0-9A-Z]{16}")),
    ("slack", re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}")),
    ("google", re.compile(r"AIza[0-9A-Za-z_-]{35}")),
    ("jwt", re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")),
    ("stripe", re.compile(r"(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{10,}")),
    # Bare AWS secret access keys carry no prefix, so they are matched by the
    # name that introduces them.
    (
        "aws",
        re.compile(
            r"(?i)((?:aws[_-]?)?secret[_-]?access[_-]?key\"?\s*[:=]\s*\"?)([A-Za-z0-9/+=]{40})"
        ),
    ),
)

MAX_DEPTH = 6


def redaction_enabled() -> bool:
    """Whether default redaction is on for this process."""
    raw = os.environ.get(DISABLE_ENV)
    if raw is None:
        return True
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def is_secret_key(name: str) -> bool:
    """Whether an attribute name says its value is a credential."""
    if KEY_ALLOWLIST.match(name):
        return False
    return bool(SECRET_KEY_PATTERN.search(name))


def redact_text(value: str) -> str:
    """Replace known credential shapes inside a string."""
    redacted = value
    for family, pattern in SECRET_PATTERNS:
        marker = REDACTION_MARKER.format(family)
        if pattern.groups:
            redacted = pattern.sub(lambda match: match.group(1) + marker, redacted)
        else:
            redacted = pattern.sub(marker, redacted)
    return redacted


def _redact(value: Any, depth: int = 0) -> Any:
    if depth > MAX_DEPTH:
        return value
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, bytes):
        try:
            text = value.decode("utf-8")
        except UnicodeDecodeError:
            return value
        redacted = redact_text(text)
        return redacted if redacted != text else value
    if isinstance(value, Mapping):
        return {key: _redact(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        items = [_redact(item, depth + 1) for item in value]
        return items if isinstance(value, list) else tuple(items)
    return value


def redact_attribute(name: str, value: Any) -> Any:
    """Redact one attribute, honouring a credential-looking name."""
    if is_secret_key(name) and isinstance(value, str) and value.strip():
        return REDACTION_MARKER.format("credential")
    return _redact(value)


def redact_attributes(attributes: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a copy of ``attributes`` with credentials replaced."""
    if not attributes:
        return {}
    return {name: redact_attribute(name, value) for name, value in attributes.items()}


def redact_span_snapshot(snapshot: dict[str, Any]) -> bool:
    """Redact a span snapshot in place. Returns True when anything changed."""
    changed = False

    attributes = redact_attributes(snapshot.get("attributes"))
    if attributes != snapshot.get("attributes"):
        snapshot["attributes"] = attributes
        changed = True

    for event in snapshot.get("events") or ():
        if not isinstance(event, Mapping):
            continue
        redacted = redact_attributes(event.get("attributes"))
        if redacted != event.get("attributes"):
            event["attributes"] = redacted
            changed = True

    for link in snapshot.get("links") or ():
        if not isinstance(link, Mapping):
            continue
        redacted = redact_attributes(link.get("attributes"))
        if redacted != link.get("attributes"):
            link["attributes"] = redacted
            changed = True

    status = snapshot.get("status")
    if isinstance(status, Mapping) and isinstance(status.get("description"), str):
        redacted = redact_text(status["description"])
        if redacted != status["description"]:
            status["description"] = redacted
            changed = True

    return changed
