import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest
import requests

EXAMPLE_PATH = Path(__file__).resolve().parents[2] / "examples" / "sdk_examples" / "monid_tavily.py"


@pytest.fixture
def example():
    spec = importlib.util.spec_from_file_location("monid_tavily", EXAMPLE_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def monid_tool(monkeypatch, example):
    monkeypatch.setenv("MONID_API_KEY", "fake-monid-key")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    tools = ModuleType("langchain_core.tools")
    tools.StructuredTool = Mock()
    tools.StructuredTool.from_function.side_effect = lambda func, **kwargs: func
    monkeypatch.setitem(sys.modules, "langchain_core.tools", tools)
    return example.monid_search_tool()


def test_monid_search_with_only_monid_key(monkeypatch, monid_tool):
    output = {"results": [{"title": "Quantum computing", "url": "https://example.com"}]}
    post = Mock(return_value=Mock(status_code=200, **{"json.return_value": {"output": output}}))
    monkeypatch.setattr(requests, "post", post)

    assert monid_tool("量子計算") == (output["results"], output)
    post.assert_called_once()
    assert post.call_args.args == ("https://api.monid.ai/v1/run",)
    assert post.call_args.kwargs["headers"] == {
        "Authorization": "Bearer fake-monid-key",
        "Content-Type": "application/json; charset=utf-8",
    }
    data = post.call_args.kwargs["data"]
    assert "量子計算".encode() in data
    assert json.loads(data) == {
        "provider": "tavily",
        "endpoint": "/search",
        "input": {
            "body": {"query": "量子計算", "max_results": 5, "search_depth": "advanced"},
        },
    }


def test_monid_vendor_error_is_returned_as_tool_content(monkeypatch, monid_tool):
    run = {
        "status": "COMPLETED",
        "providerResponse": {"httpStatus": 404, "error": "Not Found"},
    }
    monkeypatch.setattr(
        requests, "post", Mock(return_value=Mock(status_code=200, **{"json.return_value": run}))
    )

    assert monid_tool("query") == ("HTTPError('Tavily returned HTTP 404: Not Found')", {})


def test_monid_search_polls_the_original_run(monkeypatch, example, monid_tool):
    output = {"results": []}
    post = Mock(return_value=Mock(status_code=202, **{"json.return_value": {"runId": "123"}}))
    get = Mock(
        side_effect=[
            Mock(**{"json.return_value": {"status": "RUNNING"}}),
            Mock(**{"json.return_value": {"status": "COMPLETED", "output": output}}),
        ]
    )
    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(example.time, "sleep", Mock())

    assert monid_tool("query") == ([], output)
    assert [call.args for call in get.call_args_list] == [
        ("https://api.monid.ai/v1/runs/123",),
        ("https://api.monid.ai/v1/runs/123",),
    ]


def test_unset_monid_key_leaves_tool_selection_to_the_example(monkeypatch, example):
    monkeypatch.delenv("MONID_API_KEY", raising=False)

    assert example.monid_search_tool() is None
