"""
PII masking support for Neatlogs spans.

Users supply a callable that receives the full span dict and returns
the (possibly modified) span dict. Returning None drops the span
entirely. The callable is responsible for traversing and redacting any
sensitive fields.

Example::

    def redact(span: dict) -> dict:
        attrs = span.get("attributes", {})
        for key in list(attrs):
            if "email" in key or "phone" in key:
                attrs[key] = "***"
        return span

    neatlogs.init(mask=redact)
"""

from typing import Any, Callable, Dict, Optional

# Module-level registry: str(id(fn)) -> [callable, outstanding span count].
# A callable is registered once per span that uses it and released once that
# span has been masked, so a mask built per call cannot accumulate forever.
_MASK_REGISTRY: Dict[str, list] = {}


def register_mask(fn: Callable) -> str:
    """Register a mask callable and return its lookup key."""
    key = str(id(fn))
    entry = _MASK_REGISTRY.get(key)
    if entry is None:
        _MASK_REGISTRY[key] = [fn, 1]
    else:
        entry[1] += 1
    return key


def release_mask(mask_id: Any) -> None:
    """Drop one span's claim on a registered mask, freeing it at zero."""
    if not mask_id:
        return
    key = str(mask_id)
    entry = _MASK_REGISTRY.get(key)
    if entry is None:
        return
    entry[1] -= 1
    if entry[1] <= 0:
        _MASK_REGISTRY.pop(key, None)


def apply_mask(
    span_data: Dict[str, Any],
    global_mask: Optional[Callable],
) -> Optional[Dict[str, Any]]:
    """Apply the effective mask callable to *span_data*.

    Per-span mask (stored in ``attributes["neatlogs.mask_id"]``) takes
    precedence over the global mask.  Returns the (possibly modified) dict,
    or None when the mask dropped the span.
    """
    mask_id = (span_data.get("attributes") or {}).get("neatlogs.mask_id")
    mask_fn: Optional[Callable] = None

    if mask_id:
        entry = _MASK_REGISTRY.get(str(mask_id))
        mask_fn = entry[0] if entry is not None else None

    if mask_fn is None:
        mask_fn = global_mask

    if mask_fn is None:
        return span_data

    result = mask_fn(span_data)
    return result


def effective_mask(span_data: Dict[str, Any], global_mask: Optional[Callable]):
    """Return the per-span mask when registered, otherwise the global mask."""
    mask_id = (span_data.get("attributes") or {}).get("neatlogs.mask_id")
    if mask_id:
        entry = _MASK_REGISTRY.get(str(mask_id))
        if entry is not None:
            return entry[0]
    return global_mask
