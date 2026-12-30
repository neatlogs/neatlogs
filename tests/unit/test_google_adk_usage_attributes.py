"""Regression tests: the google-adk runner span carries the run's token counts.

ADK reports usage on ``Event.usage_metadata``; the wrapper read ``event.actions``, which has no
usage field, so no ADK span ever carried a token count. The counts also have to follow the shared
Gemini convention: thinking is folded into completion, a reported total is preferred, and an
explicit zero is a real count rather than a missing one.
"""

import pytest

pytest.importorskip("google.adk", reason="needs the google-adk extra")

from google.adk.agents import LlmAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import neatlogs
from neatlogs.core.google_usage import COMPLETION_INCLUDES_REASONING

PROMPT = "neatlogs.llm.token_count.prompt"
COMPLETION = "neatlogs.llm.token_count.completion"
TOTAL = "neatlogs.llm.token_count.total"
REASONING = "neatlogs.llm.token_count.reasoning"


class _LocalLlm(BaseLlm):
    usage: types.GenerateContentResponseUsageMetadata | None = None

    async def generate_content_async(self, llm_request, stream=False):
        del llm_request, stream
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text="answer")]),
            turn_complete=True,
            finish_reason=types.FinishReason.STOP,
            usage_metadata=self.usage,
        )


async def _run(suffix: str, usage) -> dict:
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    neatlogs.init(
        api_key="test-key",
        disable_export=True,
        instrumentations=["google_adk"],
        tracer_provider=provider,
        register_shutdown_handlers=False,
    )
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    app_name = f"adk-usage-{suffix}"
    sessions = InMemorySessionService()
    await sessions.create_session(app_name=app_name, user_id="user", session_id="session")

    llm = _LocalLlm(model="model")
    llm.usage = usage
    runner = neatlogs.wrap(
        Runner(
            app_name=app_name,
            agent=LlmAgent(name=f"agent_{suffix}", model=llm),
            session_service=sessions,
        )
    )

    message = types.Content(role="user", parts=[types.Part(text="question")])
    async for _ in runner.run_async(user_id="user", session_id="session", new_message=message):
        pass

    spans = [s for s in exporter.get_finished_spans() if s.name.startswith("google_adk.runner")]
    assert spans, "no google-adk runner span was recorded"
    return dict(spans[-1].attributes)


@pytest.mark.asyncio
async def test_thinking_tokens_reach_the_runner_span():
    attributes = await _run(
        "thinking",
        types.GenerateContentResponseUsageMetadata(
            prompt_token_count=3134,
            candidates_token_count=645,
            thoughts_token_count=3981,
            total_token_count=7760,
        ),
    )

    assert attributes[PROMPT] == 3134
    assert attributes[COMPLETION] == 4626
    assert attributes[REASONING] == 3981
    assert attributes[TOTAL] == 7760
    assert attributes[COMPLETION_INCLUDES_REASONING] is True


@pytest.mark.asyncio
async def test_an_explicit_zero_reaches_the_runner_span():
    attributes = await _run(
        "zero",
        types.GenerateContentResponseUsageMetadata(
            prompt_token_count=0,
            candidates_token_count=0,
            total_token_count=0,
        ),
    )

    assert attributes[PROMPT] == 0
    assert attributes[COMPLETION] == 0
    assert attributes[TOTAL] == 0
