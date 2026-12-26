<div align="center">

<h1>neatlogs</h1>

<p>LLM observability for AI agents.<br/>Instrument once. Inspect everything.</p>

<p>
  <a href="https://badge.fury.io/py/neatlogs"><img src="https://badge.fury.io/py/neatlogs.svg" alt="PyPI version" /></a>
  <img src="https://img.shields.io/badge/python-3.10+-blue.svg" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="MIT License" />
</p>

<p>
  <a href="https://neatlogs.com">Website</a> &nbsp;·&nbsp;
  <a href="https://docs.neatlogs.com">Docs</a> &nbsp;·&nbsp;
  <a href="https://app.neatlogs.com">Get API key</a> &nbsp;·&nbsp;
  <a href="https://github.com/neatlogs/skills">AI Skill</a>
</p>

<br/>

<p><i>Agent failures don't throw exceptions — they produce wrong outputs, miss tool calls, or hallucinate.<br/>Neatlogs captures every trace so you can see exactly what the model was given, what it decided, and what each step returned.</i></p>

</div>

---

![neatlogs](assets/hero.png)

## Installation

```bash
pip install neatlogs
```

Optional extras install the underlying LLM / framework libraries:

```bash
pip install "neatlogs[openai]"
pip install "neatlogs[crewai]"
pip install "neatlogs[langchain,langgraph]"
pip install "neatlogs[google-genai]"
```

Requires **Python >= 3.10, < 3.14**.

Before initialization, run the local Doctor. It sends generated non-user workflow
and tool spans through an isolated instance of the installed SDK's normalization,
masking, capture, and flush pipeline. It performs no backend request and requires
no API key:

```bash
python -m neatlogs doctor --local --json
# or: neatlogs-doctor --local --json
```

A passing local result proves that this installed SDK pipeline works. It does not
prove that an application's own instrumentors or backend export are working.
Doctor capture is enabled only inside the isolated local/probe pipeline, is
strictly bounded, and is cleared during shutdown; normal application telemetry is
never retained for diagnostics. Use `doctor --probe` to export a controlled trace
through `/v1/traces` and read that exact trace back through
`/api/traces/v3/:traceId`; HTTP acceptance or exporter flush alone is not a pass.

---

## Quickstart

```python
import neatlogs
from neatlogs import span

neatlogs.init(
    api_key="your-api-key",       # or NEATLOGS_API_KEY env var
    workflow_name="my-agent",
    instrumentations=["openai"],
)

# Import instrumented libraries AFTER init()
from openai import OpenAI


@span(kind="WORKFLOW", name="quickstart")
def main():
    client = OpenAI()
    return client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "What is AI?"}],
    )


main()
neatlogs.flush()
neatlogs.shutdown()
```

Auto-instrumentation captures LLM calls, tools, and retrievals as child spans. Use `@span(kind="WORKFLOW")` on your main function or request handler so each run shows up as a top-level trace in the dashboard.

Call `neatlogs.init()` **before** importing any instrumented library.

For long-running servers (FastAPI, Celery workers), call `init()` once at startup and decorate each request handler with `@span(kind="WORKFLOW")`. Do **not** call `flush()` / `shutdown()` per request.

Full walkthrough: [Your First Trace](https://docs.neatlogs.com/quickstart/your-first-trace).

### Payload delivery status

Normal OTLP batches are byte-limited and gzip-compressed. Deploy and verify gzip-aware trace
intake before releasing this SDK version. Captured text values are bounded to 100,000 UTF-8 bytes
and telemetry items to a 1 MB capture budget. A truncated value contains its original byte length,
SHA-256 digest, and `backend_upload_contract_unavailable`; spans/logs also carry
`neatlogs.capture.*` diagnostics, exposed through `get_delivery_diagnostics()`.

Typed-media metadata is detected without fetching remote content. Credential-bearing remote
locators are reduced to scheme/host/path, and large inline media is replaced in captured bodies by
typed unavailable metadata rather than a base64 prefix. Authenticated large-media and oversized
trace uploads are available behind the default-off `uploads_enabled=True` option (or
`NEATLOGS_UPLOADS_ENABLED=true`). The SDK masks first, prepares an API-key-authenticated upload,
PUTs only to the returned HTTPS object URL, completes backend validation, and exports only a small
canonical `ready` reference. Signed URLs and headers never enter telemetry. In-progress, rejected,
expired, or otherwise incomplete uploads fail explicitly and are exposed through
`get_delivery_diagnostics()`; an oversized item is never also sent through ordinary ingest.

### Prompt client boundary

Prompt-management requests are product-data API calls, not trace telemetry. The telemetry
`mask=` callback does not transform prompt content passed to `PromptClient`; apply any desired
prompt transformation before calling the prompt API. The prompt client authenticates with the
configured project API key and endpoint independently of the telemetry exporter.

Unpinned and label-based reads use a configurable 60-second cache by default. An expired entry is
returned immediately while one background refresh runs for that key; a refresh failure leaves the
stale entry available for the next retry. Explicitly versioned reads stay pinned to that immutable
version for the lifetime of the client. Each client retains at most 100 prompt selectors and runs
at most four background refreshes concurrently. Call `PromptClient.close()` when an explicitly
constructed client is no longer needed. `neatlogs.shutdown()` closes the module-level prompt
clients created from `init()` so a later SDK generation cannot reuse an earlier project's key or
cache. Prompt API failures do not flush, stop, or reconfigure the telemetry provider, and API
response bodies are not copied into SDK error messages.

---

## Integrate into your codebase (recommended)

The fastest way to add NeatLogs to an existing project is the official **Agent Skill** — it encodes import order, `@span` kinds, CrewAI prompt binding, and troubleshooting so your coding agent gets it right.

**Repo:** [github.com/neatlogs/skills](https://github.com/neatlogs/skills)

```bash
npx skills add neatlogs/skills --skill "neatlogs-py"
```

For **Cursor**:

```bash
npx skills add neatlogs/skills --skill "neatlogs-py" --agent "cursor"
```

No Node.js? Ask in chat: *"Install the NeatLogs AI skill from github.com/neatlogs/skills"*

Example prompts once installed:

- *"Add neatlogs tracing to my OpenAI calls"*
- *"Instrument my CrewAI agents with neatlogs"*
- *"Wrap my FastAPI handler so each request is a top-level trace"*

Full install options: [skills README](https://github.com/neatlogs/skills/blob/main/README.md).
The Wizard detects the project, downloads the needed Skill from the latest Skills
release, applies the documented instrumentation, and runs the applicable checks.

API reference: [docs.neatlogs.com](https://docs.neatlogs.com)

---

## Build datasets from instrumented executions

Use a public API user or service-account token with project access for dataset operations.
The ingestion API key remains in your existing `neatlogs.init()` or `Client` configuration.

```python
from neatlogs import datasets

api = {
	"project_id": "your-project-uuid",
	"token": "your-public-api-token",
	"base_url": "https://app.neatlogs.com",
}

created = datasets.create("Support regression", **api)
```

`create()` defaults to an empty dataset and needs no telemetry initialization.
To import cases, pass `cases=[{"input": ..., "observedOutput": ...}]`.
A case can include `expected={"value": ..., "status": "draft", "source": "human"}`.

After normal telemetry initialization, wrap your existing instrumented agent calls:

```python
with datasets.capture(
	dataset_id=created["datasetId"], environment="local", **api
) as job:
	result = instrumented_agent("Where is my order?")

published = job.wait(timeout=120)
version_id = published["datasetVersionId"]
```

To select a dataset by name, use `capture("Support regression", environment="local", **api)`.
Pass `create_if_missing=True` to create a named dataset when no match exists.
For a context-scoped client, enter `client.activate()` around the capture block.
Capture preserves that client's endpoint, sampling, masking, and media export settings.

Use `async with` for asynchronous calls:

```python
async with datasets.capture(
	dataset_id=created["datasetId"], environment="ci", **api
) as job:
	result = await instrumented_async_agent("Where is my order?")

published = await job.await_completion(timeout=120)
```

Await all work inside the capture block. Capture includes root traces started inside
that block and their recorded spans. The selected pipeline must export normally and
sample every trace. Production workloads require `environment="production"` and
`allow_production=True`.

Registration happens before the agent executes. After the block, the SDK verifies
complete export receipts and queues publication. Empty captures publish no version.
`job.status()` reads progress, and `job.wait()` raises for failed, cancelled, or partial jobs.
Use `job.abort()` before completion to cancel a recording. Async equivalents are
`job.astatus()` and `job.aabort()`.

Truncated, dropped, or unacknowledged telemetry aborts capture. An agent exception
keeps its original identity, with any capture failure available in `job.error`.
If completion has an uncertain response, call `job.retry_completion()` or
`await job.aretry_completion()` to resend the original manifest and idempotency key.

To add or change an outcome for a reviewed case, pin its dataset version and revision:

```python
updated = datasets.update_outcomes(
	created["datasetId"],
	base_version_id=version_id,
	changes=[{"caseId": case_id, "revisionId": revision_id, "outcome": "Give the tracking link"}],
	**api,
)
```

An `outcome` of `None` clears that case's outcome. Cases omitted from `changes` keep
their existing outcomes. A stale version or revision raises `DatasetError` with HTTP 409.
Dataset requests are limited to 64 KiB of serialized JSON.

---

## A/B assignment

Pass `ab_test_keys=["your-test-key"]` to `neatlogs.init()` to load and refresh randomized test settings. Call `neatlogs.ab_test(key, unit=..., fallback=...)` inside a trace to select a cached version and queue its exposure. Finish sessions or users explicitly with `complete_ab_test_unit`; assignment itself never closes a unit. See the [A/B SDK guide](neatlogs/ab_test/README.md) for delivery, external feature flags, and control fallback behavior.

## Platform features

- **[Traces](https://docs.neatlogs.com/features/traces)**: Full span trees — LLM calls, tools, retrievals, reranking, guardrails — with inputs, outputs, tokens, cost, and latency.

- **[Timeline view](https://docs.neatlogs.com/features/traces#timeline)**: See which steps ran in parallel, where latency concentrated, and where the process was idle.

- **[AI assistant](https://docs.neatlogs.com/features/traces#ai-assistant)**: Ask questions grounded in the actual span data for a trace.

- **[AI Search](https://docs.neatlogs.com/features/ai-search)**: Query traces in plain English without writing SQL.

- **[Detections](https://docs.neatlogs.com/features/detections)**: Rules that flag matching spans — regex, numeric conditions, PII, or model classifiers.

- **[Prompt management](https://docs.neatlogs.com/features/experiments)**: Version prompts, promote labels, test in the Playground.

- **[Evals](https://app.neatlogs.com/evals)**: Human review campaigns — select traces or spans (or auto-collect future ones via filters), send custom rating forms to assigned reviewers, and track batch progress and scores.

- **[Comments & voting](https://docs.neatlogs.com/features/comments)**: Pin notes to spans, @mention teammates, and thumbs-up/down vote outputs while debugging a trace.

---

## Supported libraries

Pass keys to `instrumentations` in `neatlogs.init()`. Install extras when noted.

### LLM providers

| Provider | Key | Install |
|---|---|---|
| OpenAI | `openai` | `pip install "neatlogs[openai]"` |
| Anthropic | `anthropic` | `pip install "neatlogs[anthropic]"` |
| Google Gemini | `google_genai` | `pip install "neatlogs[google-genai]"` |
| Azure AI Inference | `azure_ai_inference` | `pip install "neatlogs[azure-ai-inference]"` |
| Azure OpenAI (`AzureOpenAI` client) | `openai` | `pip install "neatlogs[azure-openai]"` |
| AWS Bedrock | `bedrock` | `pip install "neatlogs[bedrock]"` |
| LiteLLM | `litellm` | `pip install "neatlogs[litellm]"` |
| Groq | `groq` | `pip install "neatlogs[groq]"` |
| Vertex AI | `vertexai` | `pip install "neatlogs[vertexai]"` |
| Vertex AI (google-genai SDK) | `vertex_ai` | `pip install "neatlogs[vertex-ai]"` |
| Mistral | `mistralai` | `pip install "neatlogs[mistralai]"` |
| Portkey | `portkey` | `pip install "neatlogs[portkey]"` |

### Agent frameworks

| Framework | Key | Install |
|---|---|---|
| LangChain | `langchain` | `pip install "neatlogs[langchain]"` |
| LangGraph | `langgraph` | `pip install "neatlogs[langgraph]"` |
| CrewAI | `crewai` | `pip install "neatlogs[crewai]"` |
| LlamaIndex | `llamaindex` | `pip install "neatlogs[llama-index]"` |
| Haystack | `haystack` | `pip install "neatlogs[haystack]"` |
| AutoGen | `autogen` | `pip install "neatlogs[autogen-agentchat]"` |
| DSPy | `dspy` | `pip install "neatlogs[dspy]"` |
| MCP | `mcp` | `pip install "neatlogs[mcp]"` |
| Agno | `agno` | `pip install "neatlogs[agno]"` |
| Google ADK | `google_adk` | `pip install "neatlogs[google-adk]"` |
| OpenAI Agents | `openai_agents` | `pip install "neatlogs[openai-agents]"` |
| Pydantic AI | `pydantic_ai` | `pip install "neatlogs[pydantic-ai]"` |
| smolagents | `smolagents` | `pip install "neatlogs[smolagents]"` |
| Hermes | `hermes` | `pip install "neatlogs[hermes]"` (Python 3.11+) |

### Structured output & guardrails

| Library | Key | Install |
|---|---|---|
| Instructor | `instructor` | `pip install "neatlogs[instructor]"` |
| Guardrails AI | `guardrails` | `pip install "neatlogs[guardrails]"` |

### Vector stores & HTTP

| Library | Key | Notes |
|---|---|---|
| ChromaDB | `chromadb` | Auto-instrumented when installed |
| Pinecone | `pinecone` | Auto-instrumented when installed |
| Qdrant through LangChain | `langchain` | `pip install "neatlogs[qdrant]"` |
| Weaviate | `weaviate` | Auto-instrumented when installed |
| Milvus | `milvus` | `pip install "neatlogs[milvus]"` |
| Redis | `redis` | Auto-instrumented when installed |
| OpenSearch | `opensearch` | Auto-instrumented when installed |
| Elasticsearch | `elasticsearch` | Auto-instrumented when installed |
| Marqo | `marqo` | Auto-instrumented when installed |

---

## Configuration

```bash
NEATLOGS_API_KEY=your-api-key
NEATLOGS_ENDPOINT=https://ingest.neatlogs.com   # optional — this is the default
```

Get your API key from the [NeatLogs dashboard](https://app.neatlogs.com). Full `init()` options: [reference](https://docs.neatlogs.com/reference/init-reference).

### Commit and source location

Every trace records which commit of your repository produced it (`vcs.ref.head.revision`,
`vcs.ref.head.name`, `vcs.repository.url.full`) so it can be matched to your code. The SDK
takes the first of: `init(release=...)` / `NEATLOGS_RELEASE` when it is a full commit SHA,
`vcs.*` values you set in `OTEL_RESOURCE_ATTRIBUTES`, the `.git` checkout that tracks the file
calling `init()`, then your host's commit variable (Vercel, Netlify, Render, Railway, Heroku and
others). A CI job's variable is used when the code runs inside that job's checkout. Otherwise no
commit is sent: the folder a process is started from does not say which code it runs. The branch
and repository are only sent when they belong to the same commit, and never with credentials.
`neatlogs.vcs.dirty` is set when uncommitted changes were seen at startup; its absence does not
mean the checkout was clean. Most container images ship without `.git`, so pass the commit at
build time:

```dockerfile
ARG GIT_SHA
ENV NEATLOGS_RELEASE=$GIT_SHA   # docker build --build-arg GIT_SHA=$(git rev-parse HEAD) .
```

Spans also record the file and line of your code that started them, including spans the SDK
captures automatically. The path is never absolute: it starts at your repository, or at your
application's folder when there is no `.git`. `neatlogs.code.file.revision` is the trace's
commit when git confirms that it holds the file; without a `git` binary nothing is confirmed. If your application is installed into `site-packages`, name its
packages with `NEATLOGS_SOURCE_PACKAGES=my_app,my_lib`. Turn these off with
`NEATLOGS_VCS_DETECT=false` and `NEATLOGS_CAPTURE_CODE_LOCATION=false`.

### Doctor diagnostics

Validate the SDK's final normalized and masked telemetry envelope without sending data:

```bash
neatlogs doctor --local
# or
neatlogs-doctor --local --json
```

To verify the complete ingestion path, export a controlled trace through the existing
`POST /v1/traces` route and read that exact trace back through
`GET /api/traces/v3/:traceId`:

```bash
NEATLOGS_API_KEY=your-api-key neatlogs doctor --probe --json
```

Local mode is network-free and uses generated diagnostic data. Probe mode reports the first failing backend stage with a stable reason code and never prints the API key.

---

## Examples

Runnable reference apps live in [`examples/sdk_examples/`](examples/sdk_examples/). Each folder has a `requirements.txt` (PyPI install) and `.env.example`.

| Example | Framework | Run |
|---------|-----------|-----|
| `anthropic_multiagent/` | Anthropic + Bedrock | `python main.py` |
| `openai_multiagent/` | OpenAI via Azure | `python main.py` |
| `google_genai_multiagent/` | Google GenAI | `python main.py` |
| `langchain_react/` | LangChain ReAct | `python react_agent.py` |
| `langgraph_multiagent/` | LangGraph | `python main.py` |
| `langgraph_research_assistant/` | LangGraph | `python main.py` |
| `marketing_strategy_demo/` | CrewAI + Gemini search | `python main.py` |
| `neatlogs_support_bot/` | CrewAI RAG bot | `python main.py` |
| `reasoning_model_workflow/` | Multi-provider reasoning | `python main.py` |
| `support_copilot_demo/` | Support agent demo traces | `RUN=A python support_copilot.py` |
| `support_copilot_demo_triaged/` | Post-Triage support demo | `SENDGRID_FAKE_SUCCESS=1 RUN=B python support_copilot.py` |

**Adding NeatLogs to your own code?** Use the [AI skill](#integrate-into-your-codebase-recommended) above — not copy-paste from this README.

---

## Best practices

1. **`init()` before LLM imports** — auto-instrumentation patches libraries at import time.
2. **Wrap script/server entry points in `@span(kind="WORKFLOW")`** — each run gets a clear top-level trace in the dashboard.
3. **Use auto-instrumentation first** — only add more `@span` decorators for custom orchestration.
4. **`trace()` for prompts and sessions** — not as a wrapper around `@span(kind="WORKFLOW")`.
5. **`workflow_name` = feature name** — put env/version/tech stack in `tags=`.
6. **Scripts:** `flush()` then `shutdown()` at exit. **Servers:** `init()` once, no per-request shutdown.

---

## License

MIT — see [LICENSE](LICENSE).

## Local replay

Run your own Python agent with saved tool results, compare a pinned dataset, or resume a whole-dataset run. Native sync/async replay supports OpenAI Chat/Responses and Google generate_content when complete raw recordings are available. See [Local replay](LOCAL_REPLAY.md) for setup, supported forms and the Python CLI.
