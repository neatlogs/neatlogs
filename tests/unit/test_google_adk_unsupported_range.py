"""ADK tracing below the OpenInference instrumentor's range.

The instrumentor that produces agent and model spans requires ``google-adk >=
2.10.0``. Below that it instruments nothing, which used to leave a wrapped
runner with a single untyped span: no model call, no output, no token usage.
"""

import asyncio

import pytest

pytest.importorskip("google.adk")

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import neatlogs


def _outside_range():
    """Version gate, tolerant of main where the helper does not exist yet."""
    try:
        from neatlogs.google_adk import _adk_outside_instrumented_range
    except ImportError:
        return ("unknown", "unknown")
    return _adk_outside_instrumented_range()


class _LocalLlm:
    """Built lazily so the module imports without adk installed."""


async def _run_wrapped_agent():
    from google.adk.agents import LlmAgent
    from google.adk.models.base_llm import BaseLlm
    from google.adk.models.llm_response import LlmResponse
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types

    class LocalLlm(BaseLlm):
        async def generate_content_async(self, llm_request, stream=False):
            yield LlmResponse(
                content=types.Content(role="model", parts=[types.Part(text="answer")]),
                turn_complete=True,
                usage_metadata=types.GenerateContentResponseUsageMetadata(
                    prompt_token_count=8,
                    candidates_token_count=5,
                    total_token_count=13,
                ),
            )

    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    neatlogs.init(
        api_key="test-key",
        disable_export=True,
        instrumentations=[],
        tracer_provider=provider,
        register_shutdown_handlers=False,
    )

    sessions = InMemorySessionService()
    await sessions.create_session(app_name="app", user_id="u", session_id="s")
    runner = Runner(
        app_name="app",
        agent=LlmAgent(name="agent_x", model=LocalLlm(model="model_x"), instruction="i"),
        session_service=sessions,
    )
    runner = neatlogs.wrap(runner)
    message = types.Content(role="user", parts=[types.Part(text="question")])
    async for _ in runner.run_async(user_id="u", session_id="s", new_message=message):
        pass
    return {span.name: span for span in exporter.get_finished_spans()}


def test_runner_span_is_typed_for_openinference_consumers():
    spans = asyncio.run(_run_wrapped_agent())
    runner_span = spans.get("google_adk.runner.run_async")
    assert runner_span is not None, sorted(spans)
    assert runner_span.attributes["openinference.span.kind"] == "WORKFLOW"


def test_model_span_is_recorded_when_the_instrumentor_is_inert():
    if _outside_range() is None:
        pytest.skip("installed google-adk is inside the instrumentor's range")

    spans = asyncio.run(_run_wrapped_agent())
    llm_span = spans.get("google_adk.llm.generate_content")
    assert llm_span is not None, sorted(spans)
    assert llm_span.attributes["openinference.span.kind"] == "LLM"
    assert llm_span.attributes["input.value"] == "question"
    assert llm_span.attributes["output.value"] == "answer"
    assert llm_span.attributes["neatlogs.llm.usage.input_tokens"] == 8
    assert llm_span.attributes["neatlogs.llm.usage.output_tokens"] == 5
    assert llm_span.attributes["neatlogs.llm.usage.total_tokens"] == 13
