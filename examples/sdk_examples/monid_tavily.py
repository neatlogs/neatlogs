"""Monid transport for the iterative research example."""

import json
import os
import time

MONID_API = "https://api.monid.ai"


def search(query: str, api_key: str, *, max_results: int, search_depth: str) -> tuple:
    import requests

    headers = {"Authorization": f"Bearer {api_key}"}
    payload = {
        "provider": "tavily",
        "endpoint": "/search",
        "input": {
            "body": {
                "query": query,
                "max_results": max_results,
                "search_depth": search_depth,
            }
        },
    }
    deadline = time.monotonic() + 60
    response = requests.post(
        f"{MONID_API}/v1/run",
        headers={**headers, "Content-Type": "application/json; charset=utf-8"},
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        timeout=60,
    )
    response.raise_for_status()
    run = response.json()
    if response.status_code == 202:
        run_url = f"{MONID_API}/v1/runs/{run['runId']}"
        while True:
            time.sleep(min(2, max(0, deadline - time.monotonic())))
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Monid run timed out")
            response = requests.get(run_url, headers=headers, timeout=remaining)
            response.raise_for_status()
            run = response.json()
            if run["status"] in ("COMPLETED", "FAILED", "TIMED_OUT", "STOPPED", "BLOCKED"):
                break

    if run.get("status") not in (None, "COMPLETED"):
        raise RuntimeError(f"Monid run {run['status']}")

    provider_response = run.get("providerResponse") or {}
    if provider_response.get("httpStatus", 200) >= 400:
        # TavilySearchResults returns the exception representation as tool content.
        error = requests.HTTPError(
            f"Tavily returned HTTP {provider_response['httpStatus']}: "
            f"{provider_response.get('error')}"
        )
        return repr(error), {}
    output = run["output"]
    return output["results"], output


def monid_search_tool():
    api_key = os.getenv("MONID_API_KEY")
    if not api_key:
        return None

    from langchain_core.tools import StructuredTool

    def web_search(query: str) -> tuple:
        return search(query, api_key, max_results=5, search_depth="advanced")

    return StructuredTool.from_function(
        web_search,
        description="Search the web for current information on quantum computing and technology",
        response_format="content_and_artifact",
    )
