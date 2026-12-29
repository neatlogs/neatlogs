import io
import json
from types import SimpleNamespace

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

from neatlogs.bedrock import _vendor_from_model, wrap_bedrock_client


def _client(exporter, **methods):
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    import neatlogs._wrap_utils as wu

    wu._wrapper_tracer = None
    meta = SimpleNamespace(service_model=SimpleNamespace(service_name="bedrock-runtime"))
    return wrap_bedrock_client(SimpleNamespace(meta=meta, **methods))


def _last_attrs(exporter):
    return dict(exporter.get_finished_spans()[-1].attributes)


@pytest.mark.parametrize(
    ("model_id", "expected"),
    [
        ("global.anthropic.claude-sonnet-4-20250514-v1:0", "anthropic"),
        (
            "arn:aws:bedrock:us-east-1:123456789012:inference-profile/global.anthropic.claude-sonnet-4-20250514-v1:0",
            "anthropic",
        ),
        ("jp.anthropic.claude-sonnet-4-20250514-v1:0", "anthropic"),
        ("au.anthropic.claude-sonnet-4-20250514-v1:0", "anthropic"),
        ("ca.amazon.nova-lite-v1:0", "amazon"),
        ("br.anthropic.claude-sonnet-4-20250514-v1:0", "anthropic"),
        ("us.anthropic.claude-3-5-sonnet-20241022-v2:0", "anthropic"),
        ("eu.amazon.nova-pro-v1:0", "amazon"),
        ("apac.meta.llama3-3-70b-instruct-v1:0", "meta"),
        ("us-gov.anthropic.claude-3-5-sonnet-20240620-v1:0", "anthropic"),
        ("anthropic.claude-3-5-sonnet-20240620-v1:0", "anthropic"),
        ("moonshotai.kimi-k2.5", "moonshotai"),
        ("br.moonshotai.kimi-k2.5", "moonshotai"),
        ("", "bedrock"),
        (None, "bedrock"),
    ],
)
def test_vendor_from_model_strips_inference_profile_prefixes(model_id, expected):
    assert _vendor_from_model(model_id) == expected


@pytest.mark.parametrize(
    "model_id",
    [
        "global.anthropic.claude-sonnet-4-20250514-v1:0",
        "arn:aws:bedrock:us-east-1:123456789012:inference-profile/global.anthropic.claude-sonnet-4-20250514-v1:0",
    ],
)
def test_invoke_model_global_profile_extracts_anthropic_response(in_memory_span_exporter, model_id):
    response_payload = {
        "content": [
            {"type": "text", "text": "Checking weather."},
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "get_weather",
                "input": {"city": "Madrid"},
            },
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
    raw = json.dumps(response_payload).encode()
    client = _client(
        in_memory_span_exporter,
        invoke_model=lambda **kw: {"body": io.BytesIO(raw)},
    )

    client.invoke_model(
        modelId=model_id,
        body=json.dumps({"messages": [{"role": "user", "content": "Weather?"}]}),
    )

    attrs = _last_attrs(in_memory_span_exporter)
    assert attrs["neatlogs.llm.system"] == "anthropic"
    assert attrs["neatlogs.llm.output_messages.0.content"] == "Checking weather."
    assert attrs["neatlogs.llm.token_count.prompt"] == 10
    assert attrs["neatlogs.llm.token_count.completion"] == 5
    assert attrs["neatlogs.llm.token_count.total"] == 15
    assert attrs["neatlogs.llm.tool_calls.0.id"] == "toolu_1"
    assert attrs["neatlogs.llm.tool_calls.0.name"] == "get_weather"
    assert attrs["neatlogs.llm.finish_reason"] == "tool_use"


def test_converse_and_streaming_global_profile_set_vendor_system(in_memory_span_exporter):
    model_id = "global.anthropic.claude-sonnet-4-20250514-v1:0"
    converse_resp = {
        "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 3, "outputTokens": 2, "totalTokens": 5},
    }
    stream_events = [
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "ok"}}},
        {"messageStop": {"stopReason": "end_turn"}},
    ]
    invoke_stream_events = [
        {
            "chunk": {
                "bytes": json.dumps(
                    {"type": "content_block_delta", "delta": {"text": "ok"}}
                ).encode()
            }
        }
    ]
    client = _client(
        in_memory_span_exporter,
        converse=lambda **kw: converse_resp,
        converse_stream=lambda **kw: {"stream": iter(stream_events)},
        invoke_model_with_response_stream=lambda **kw: {"body": iter(invoke_stream_events)},
    )

    client.converse(modelId=model_id, messages=[{"role": "user", "content": [{"text": "hi"}]}])
    assert _last_attrs(in_memory_span_exporter)["neatlogs.llm.system"] == "anthropic"

    list(
        client.converse_stream(
            modelId=model_id, messages=[{"role": "user", "content": [{"text": "hi"}]}]
        )["stream"]
    )
    assert _last_attrs(in_memory_span_exporter)["neatlogs.llm.system"] == "anthropic"

    list(
        client.invoke_model_with_response_stream(
            modelId=model_id,
            body=json.dumps({"messages": [{"role": "user", "content": "hi"}]}),
        )["body"]
    )
    assert _last_attrs(in_memory_span_exporter)["neatlogs.llm.system"] == "anthropic"
