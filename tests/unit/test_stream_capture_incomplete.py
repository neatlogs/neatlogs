"""A capture that dropped chunks must count as an incomplete stream."""

import json

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from neatlogs.core.span_processor import NeatlogsSpanProcessor
from neatlogs.trace_audit import audit_readable_spans


def _run_overflowed_stream(flag: str):
    provider = TracerProvider()
    sink = InMemorySpanExporter()
    provider.add_span_processor(
        NeatlogsSpanProcessor(
            emit_completion_markers=False,
            own_all_spans=True,
            release="v1",
        )
    )
    provider.add_span_processor(SimpleSpanProcessor(sink))
    tracer = provider.get_tracer("neatlogs.test")

    try:
        with tracer.start_as_current_span(
            "sse_workflow",
            attributes={
                "neatlogs.span.kind": "WORKFLOW",
                "input.value": json.dumps({"query": "stream answer"}),
            },
        ) as root_span:
            with tracer.start_as_current_span(
                "lookup_tool",
                attributes={
                    "neatlogs.span.kind": "TOOL",
                    "neatlogs.tool.name": "lookup_tool",
                    "input.value": json.dumps({"id": "1"}),
                    "output.value": json.dumps({"intermediate": "child-tool-result"}),
                },
            ):
                pass
            # what _mark_chunk_overflow() writes when the capture dropped chunks
            root_span.set_attribute(flag, True)
    finally:
        provider.shutdown()

    finished = sink.get_finished_spans()
    root = next(s for s in finished if s.name == "sse_workflow")
    return dict(root.attributes or {}), audit_readable_spans(finished)


def test_capture_incomplete_root_does_not_backfill_child_output():
    # _wrap_utils._mark_chunk_overflow sets neatlogs.stream.capture_incomplete on the
    # span whose chunks were dropped. The processor and the audit read
    # neatlogs.stream.incomplete, so the dropped-chunk flag was never seen: the root
    # got the child tool output promoted onto it and the trace audited as replayable.
    root_attrs, report = _run_overflowed_stream("neatlogs.stream.capture_incomplete")

    assert "output.value" not in root_attrs
    assert "neatlogs.workflow.output" not in root_attrs
    assert report["jev_ready"] is False
    assert report["replay_ready"] is False


def test_both_incomplete_flags_behave_the_same():
    for flag in ("neatlogs.stream.incomplete", "neatlogs.stream.capture_incomplete"):
        root_attrs, report = _run_overflowed_stream(flag)
        assert "output.value" not in root_attrs, flag
        assert report["replay_ready"] is False, flag
