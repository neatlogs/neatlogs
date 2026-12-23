import pytest

import neatlogs.client as client_module


@pytest.mark.parametrize(
    "explicit, env, chosen",
    [
        (None, None, client_module.DEFAULT_INGEST_ENDPOINT),
        (None, "https://dev.example.test", "https://dev.example.test"),
        (
            "https://explicit.example.test",
            "https://dev.example.test",
            "https://explicit.example.test",
        ),
    ],
)
def test_client_resolves_its_endpoint_like_init(monkeypatch, explicit, env, chosen):
    if env is None:
        monkeypatch.delenv("NEATLOGS_ENDPOINT", raising=False)
    else:
        monkeypatch.setenv("NEATLOGS_ENDPOINT", env)
    seen = []
    real_exporter = client_module.OTLPSpanExporter

    def recording_exporter(*args, **kwargs):
        seen.append(kwargs["endpoint"])
        return real_exporter(*args, **kwargs)

    monkeypatch.setattr(client_module, "OTLPSpanExporter", recording_exporter)
    options = {"endpoint": explicit} if explicit else {}
    client = client_module.Client(api_key="test-key", workflow_name="endpoint-test", **options)
    try:
        assert seen == [client_module._normalize_traces_endpoint(chosen)]
    finally:
        client.shutdown()
