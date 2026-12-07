import logging

import pytest
from opentelemetry._logs import SeverityNumber
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter, SimpleLogRecordProcessor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import neatlogs
from neatlogs._wrap_utils import set_neatlogs_provider
from neatlogs.core.log import NeatlogsLoggingHandler


@pytest.fixture
def captured():
    spans = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(spans))
    set_neatlogs_provider(tracer_provider)
    logs = InMemoryLogRecordExporter()
    log_provider = LoggerProvider()
    log_provider.add_log_record_processor(SimpleLogRecordProcessor(logs))
    handler = NeatlogsLoggingHandler(lambda: log_provider, level=logging.DEBUG)
    app_logger = logging.getLogger("storefront.orders")
    app_logger.setLevel(logging.DEBUG)
    app_logger.addHandler(handler)
    try:
        yield app_logger, handler, spans, logs
    finally:
        app_logger.removeHandler(handler)
        set_neatlogs_provider(None)


def test_stdlib_records_attach_to_the_active_neatlogs_span(captured):
    app_logger, _, spans, logs = captured

    @neatlogs.span(kind="TOOL", name="orders.lookup")
    def lookup(order_id):
        app_logger.warning("Order %s has no shipping address", order_id)

    lookup(42)

    [span] = [span for span in spans.get_finished_spans() if span.name == "orders.lookup"]
    [exported] = logs.get_finished_logs()
    record = exported.log_record
    assert record.body == "Order 42 has no shipping address"
    assert record.severity_number == SeverityNumber.WARN
    assert record.severity_text == "WARNING"
    assert record.trace_id == span.context.trace_id
    assert record.span_id == span.context.span_id
    assert record.attributes["code.filepath"].endswith("test_stdlib_log_capture.py")
    assert record.attributes["code.function"] == "lookup"
    assert exported.instrumentation_scope.name == "storefront.orders"


def test_exceptions_carry_type_message_and_stack(captured):
    app_logger, _, _, logs = captured

    @neatlogs.span(kind="TOOL", name="orders.charge")
    def charge():
        try:
            raise ValueError("card declined")
        except ValueError:
            app_logger.exception("Charge failed")

    charge()

    record = logs.get_finished_logs()[0].log_record
    assert record.severity_number == SeverityNumber.ERROR
    assert record.attributes["exception.type"] == "ValueError"
    assert record.attributes["exception.message"] == "card declined"
    assert "raise ValueError" in record.attributes["exception.stacktrace"]


def test_internal_loggers_are_skipped_but_captured_stdout_is_kept(captured):
    _, handler, _, logs = captured
    for name in ("neatlogs.exporter", "opentelemetry.sdk", "neatlogs.stdout"):
        handler.handle(
            logging.LogRecord(name, logging.INFO, __file__, 1, "line from %s", (name,), None)
        )

    assert [record.log_record.body for record in logs.get_finished_logs()] == [
        "line from neatlogs.stdout"
    ]


def test_handler_level_filters_records(captured):
    app_logger, handler, _, logs = captured
    handler.setLevel(logging.WARNING)

    app_logger.info("Loaded 3 messages")
    app_logger.error("History load failed")

    assert [record.log_record.body for record in logs.get_finished_logs()] == [
        "History load failed"
    ]
