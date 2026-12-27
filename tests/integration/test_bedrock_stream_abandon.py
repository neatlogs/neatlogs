"""A Bedrock stream the caller stops reading is not a finished answer.

The shared stream wrapper marks an abandoned stream with ``neatlogs.stream.cancelled``;
the Bedrock Converse and InvokeModel generators end their span as a normal, successful
completion instead, so a trace claims the model finished when the caller walked away.
"""

from types import SimpleNamespace

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor


def _setup_tracer(exporter):
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    import neatlogs._wrap_utils as _wu

    _wu._wrapper_tracer = None
    return provider


def _fake_bedrock_client(**methods):
    service_model = SimpleNamespace(service_name="bedrock-runtime")
    meta = SimpleNamespace(service_model=service_model)
    return SimpleNamespace(meta=meta, **methods)


def test_converse_stream_marks_an_abandoned_stream_cancelled(in_memory_span_exporter):
    _setup_tracer(in_memory_span_exporter)

    from neatlogs.bedrock import wrap_bedrock_client

    def events():
        yield {"contentBlockDelta": {"delta": {"text": "Hello "}, "contentBlockIndex": 0}}
        yield {"contentBlockDelta": {"delta": {"text": "world"}, "contentBlockIndex": 0}}
        yield {"messageStop": {"stopReason": "end_turn"}}

    client = _fake_bedrock_client(converse_stream=lambda **kwargs: {"stream": events()})
    wrap_bedrock_client(client)

    resp = client.converse_stream(
        modelId="anthropic.claude-3-5-sonnet-20240620-v1:0",
        messages=[{"role": "user", "content": [{"text": "Hi"}]}],
    )
    stream = resp["stream"]
    for _ in stream:
        break  # the caller stops reading: the answer was never finished
    stream.close()

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes.get("neatlogs.stream.cancelled") is True


def test_invoke_stream_marks_an_abandoned_stream_cancelled(in_memory_span_exporter):
    _setup_tracer(in_memory_span_exporter)

    from neatlogs.bedrock import wrap_bedrock_client

    def chunks():
        for text in ("Hello ", "world"):
            payload = {"type": "content_block_delta", "delta": {"text": text}}
            yield {"chunk": {"bytes": __import__("json").dumps(payload).encode()}}

    client = _fake_bedrock_client(invoke_model_with_response_stream=lambda **kwargs: {"body": chunks()})
    wrap_bedrock_client(client)

    resp = client.invoke_model_with_response_stream(
        modelId="anthropic.claude-3-5-sonnet-20240620-v1:0",
        body=b"{}",
    )
    body = resp["body"]
    for _ in body:
        break
    body.close()

    spans = in_memory_span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes.get("neatlogs.stream.cancelled") is True
