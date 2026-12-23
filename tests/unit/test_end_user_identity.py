"""End-user identity resolution is per field.

An explicit per-call argument wins for that field, and the identify()
context fills in the other field. Passing only end_user_id must not drop
metadata set via identify(), and vice versa.
"""

import json

from neatlogs.core.end_user import (
    END_USER_ID_KEY,
    END_USER_METADATA_KEY,
    apply_end_user_attributes,
)
from neatlogs.core.identity import identify


class _Span:
    def __init__(self):
        self.attrs = {}

    def set_attribute(self, key, value):
        self.attrs[key] = value


def test_explicit_id_keeps_context_metadata():
    span = _Span()
    with identify(end_user_id="ctx_user", end_user_metadata={"plan": "pro"}):
        apply_end_user_attributes(span, end_user_id="explicit_user", is_root=True)

    assert span.attrs[END_USER_ID_KEY] == "explicit_user"
    assert json.loads(span.attrs[END_USER_METADATA_KEY]) == {"plan": "pro"}


def test_explicit_metadata_keeps_context_id():
    span = _Span()
    with identify(end_user_id="ctx_user", end_user_metadata={"plan": "pro"}):
        apply_end_user_attributes(span, end_user_metadata={"tier": "free"}, is_root=True)

    assert span.attrs[END_USER_ID_KEY] == "ctx_user"
    assert json.loads(span.attrs[END_USER_METADATA_KEY]) == {"tier": "free"}


def test_context_only_and_explicit_only_unchanged():
    span = _Span()
    with identify(end_user_id="ctx_user", end_user_metadata={"plan": "pro"}):
        apply_end_user_attributes(span, is_root=True)
    assert span.attrs[END_USER_ID_KEY] == "ctx_user"
    assert json.loads(span.attrs[END_USER_METADATA_KEY]) == {"plan": "pro"}

    span = _Span()
    apply_end_user_attributes(
        span,
        end_user_id="explicit_user",
        end_user_metadata={"tier": "free"},
        is_root=True,
    )
    assert span.attrs[END_USER_ID_KEY] == "explicit_user"
    assert json.loads(span.attrs[END_USER_METADATA_KEY]) == {"tier": "free"}
