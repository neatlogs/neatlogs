import importlib
import logging
import time

import pytest
from opentelemetry._logs import SeverityNumber
from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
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

    @neatlogs.span(kind="TOOL", name="stdout.capture")
    def emit():
        for name in ("neatlogs.exporter", "opentelemetry.sdk", "neatlogs.stdout"):
            handler.handle(
                logging.LogRecord(name, logging.INFO, __file__, 1, "line from %s", (name,), None)
            )

    emit()

    assert [record.log_record.body for record in logs.get_finished_logs()] == [
        "line from neatlogs.stdout"
    ]


def test_handler_level_filters_records(captured):
    app_logger, handler, _, logs = captured
    handler.setLevel(logging.WARNING)

    @neatlogs.span(kind="TOOL", name="history.load")
    def load():
        app_logger.info("Loaded 3 messages")
        app_logger.error("History load failed")

    load()

    assert [record.log_record.body for record in logs.get_finished_logs()] == [
        "History load failed"
    ]


init_module = importlib.import_module("neatlogs.init")


def _neatlogs_root_handlers():
    return [h for h in logging.getLogger().handlers if isinstance(h, NeatlogsLoggingHandler)]


def test_records_outside_a_neatlogs_span_are_dropped_under_an_unrelated_host_tracer(captured):
    app_logger, _, spans, logs = captured
    host = TracerProvider().get_tracer("host-app")

    @neatlogs.span(kind="TOOL", name="orders.lookup")
    def lookup():
        app_logger.warning("inside neatlogs")

    with host.start_as_current_span("host.request"):
        app_logger.warning("host-only log")
        lookup()

    exported = [item.log_record for item in logs.get_finished_logs()]
    assert [record.body for record in exported] == ["inside neatlogs"]
    [span] = [span for span in spans.get_finished_spans() if span.name == "orders.lookup"]
    assert exported[0].span_id == span.context.span_id


@pytest.mark.parametrize("configuration", ["argument", "environment", "no_api_key"])
def test_disabled_export_attaches_no_log_exporter_or_root_handler(monkeypatch, configuration):
    monkeypatch.delenv("NEATLOGS_DISABLE_EXPORT", raising=False)
    monkeypatch.delenv("NEATLOGS_API_KEY", raising=False)
    exporters = []
    monkeypatch.setattr(
        OTLPLogExporter, "__init__", lambda self, **kwargs: exporters.append(kwargs)
    )
    options = {"capture_logs": True, "instrumentations": [], "register_shutdown_handlers": False}
    if configuration == "argument":
        options.update(api_key="test-key", disable_export=True)
    elif configuration == "environment":
        monkeypatch.setenv("NEATLOGS_DISABLE_EXPORT", "true")
        options.update(api_key="test-key")
    neatlogs.init(**options)
    try:
        assert exporters == []
        assert _neatlogs_root_handlers() == []
        assert init_module.get_log_provider() is not None
    finally:
        init_module.shutdown(timeout_millis=1000)


def test_a_timed_out_shutdown_detaches_the_root_handler_so_reinit_emits_once(monkeypatch):
    monkeypatch.delenv("NEATLOGS_DISABLE_EXPORT", raising=False)
    options = {
        "api_key": "test-key",
        "endpoint": "http://127.0.0.1:9",
        "capture_logs": True,
        "instrumentations": [],
        "register_shutdown_handlers": False,
    }
    neatlogs.init(**options)
    assert len(_neatlogs_root_handlers()) == 1
    monkeypatch.setattr(
        init_module._log_provider, "shutdown", lambda *args, **kwargs: time.sleep(0.3)
    )

    assert init_module.shutdown(timeout_millis=20) is False
    assert _neatlogs_root_handlers() == []

    neatlogs.init(**options)
    emitted = []
    monkeypatch.setattr(NeatlogsLoggingHandler, "emit", lambda self, record: emitted.append(record))
    try:
        logging.getLogger("storefront.orders").warning("Reinitialized once")
        assert [record.getMessage() for record in emitted] == ["Reinitialized once"]
    finally:
        init_module.shutdown(timeout_millis=2000)
