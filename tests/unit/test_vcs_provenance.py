"""Commit provenance on the resource and call sites on auto-captured spans."""

import inspect
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import time

import pytest
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import neatlogs
from neatlogs.core import code_location, vcs
from neatlogs.core.span_processor import NeatlogsSpanProcessor

SHA = "0123456789abcdef0123456789abcdef01234567"
OTHER_SHA = "fedcba9876543210fedcba9876543210fedcba98"
PLATFORM_VARS = (
    "VERCEL",
    "NETLIFY",
    "RAILWAY_ENVIRONMENT",
    "RAILWAY_ENVIRONMENT_NAME",
    "RENDER",
    "DYNO",
    "AWS_APP_ID",
    "WORKERS_CI",
    "CF_PAGES",
    "GITHUB_ACTIONS",
    "GITLAB_CI",
    "CIRCLECI",
    "BUILDKITE",
    "CODEBUILD_BUILD_ID",
    "BITBUCKET_BUILD_NUMBER",
    "TF_BUILD",
    "OTEL_RESOURCE_ATTRIBUTES",
    "NEATLOGS_RELEASE",
    "NEATLOGS_VCS_DETECT",
)


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    for name in PLATFORM_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _index(*names):
    entries = b""
    for name in names:
        entry = bytes(60) + min(len(name), 0xFFF).to_bytes(2, "big") + name.encode()
        entries += entry + bytes(8 - len(entry) % 8)
    return b"DIRC" + (2).to_bytes(4, "big") + len(names).to_bytes(4, "big") + entries + bytes(20)


def _fake_repo(
    root, *, sha=SHA, head="ref: refs/heads/main\n", packed=None, origin=None, tracked=("agent.py",)
):
    """A repository written by hand, with an empty file per tracked name."""
    git_dir = root / ".git"
    (git_dir / "refs" / "heads").mkdir(parents=True)
    (git_dir / "HEAD").write_text(head)
    (git_dir / "index").write_bytes(_index(*tracked))
    if packed:
        (git_dir / "packed-refs").write_text(
            f"# pack-refs with: peeled\n{packed} refs/heads/main\n"
        )
    else:
        (git_dir / "refs" / "heads" / "main").write_text(sha + "\n")
    if origin:
        (git_dir / "config").write_text(
            '[core]\n\tbare = false\n[remote "origin"]\n'
            f"\turl = {origin}\n\tfetch = +refs/heads/*:refs/remotes/origin/*\n"
        )
    for name in tracked:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("")
    return git_dir


def detect(release=None, *, source=None, declared=None):
    identity = vcs.CommitIdentity(release, source_file=source and str(source))
    return identity.attributes(declared or {})


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("git@github.com:acme/agent.git", "https://github.com/acme/agent"),
        (
            "https://x-access-token:ghs_secret@github.com/acme/agent.git",
            "https://github.com/acme/agent",
        ),
        (
            "https://gitlab-ci-token:glcbt-secret@gitlab.com/g/sub/agent.git",
            "https://gitlab.com/g/sub/agent",
        ),
        ("ssh://git@github.com:22/acme/agent.git", "https://github.com/acme/agent"),
        ("https://GitHub.com/acme/agent/", "https://github.com/acme/agent"),
        ("file:///srv/repos/agent.git", None),
        ("/srv/repos/agent", None),
        ("https://github.com/../agent", None),
        ("", None),
    ],
)
def test_repository_url_is_normalized_without_credentials(raw, expected):
    assert vcs.normalize_repository_url(raw) == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        (SHA, SHA),
        (SHA.upper(), SHA),
        (f"  {SHA}\n", SHA),
        (SHA[:7], None),
        ("v1.2.3", None),
        (None, None),
    ],
)
def test_only_full_commit_shas_are_accepted(value, expected):
    assert vcs.valid_sha(value) == expected


def test_platform_commit_needs_its_marker(clean_env, monkeypatch):
    monkeypatch.setenv("VERCEL_GIT_COMMIT_SHA", SHA)
    monkeypatch.setenv("GIT_COMMIT", OTHER_SHA)
    assert detect() == {}

    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setenv("VERCEL_GIT_COMMIT_REF", "main")
    monkeypatch.setenv("VERCEL_GIT_PROVIDER", "github")
    monkeypatch.setenv("VERCEL_GIT_REPO_OWNER", "acme")
    monkeypatch.setenv("VERCEL_GIT_REPO_SLUG", "agent")
    assert detect() == {
        vcs.REVISION: SHA,
        vcs.SOURCE: "vercel",
        vcs.BRANCH: "main",
        vcs.REPOSITORY: "https://github.com/acme/agent",
    }


def test_marked_platform_with_an_invalid_commit_falls_through(clean_env, monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("RENDER_GIT_COMMIT", "abc1234")
    monkeypatch.setenv("DYNO", "web.1")
    monkeypatch.setenv("HEROKU_SLUG_COMMIT", SHA)
    assert detect() == {vcs.REVISION: SHA, vcs.SOURCE: "heroku"}


def test_the_working_directory_is_never_evidence(clean_env, monkeypatch):
    launched_from, app = clean_env / "launched_from", clean_env / "app"
    launched_from.mkdir()
    app.mkdir()
    _fake_repo(launched_from)
    (app / "agent.py").write_text("")
    monkeypatch.chdir(launched_from)
    assert detect() == {}
    assert detect(source=app / "agent.py") == {}


def test_a_file_the_repository_does_not_track_is_not_evidence(clean_env):
    _fake_repo(clean_env, tracked=("agent.py", "src/handlers.py"))
    assert detect(source=clean_env / "src" / "handlers.py")[vcs.REVISION] == SHA
    for untracked in ("handlers.py", "agent.pyc"):
        (clean_env / untracked).write_text("")
        assert detect(source=clean_env / untracked) == {}


CI = {
    "GITHUB_ACTIONS": "true",
    "GITHUB_REF_NAME": "42/merge",
    "GITHUB_HEAD_REF": "fix/retry",
    "GITHUB_SERVER_URL": "https://github.com",
    "GITHUB_REPOSITORY": "acme/agent",
}


def test_ci_names_the_merge_commit_that_is_checked_out(clean_env, monkeypatch):
    _fake_repo(clean_env, head=SHA + "\n")
    for name, value in {**CI, "GITHUB_SHA": SHA}.items():
        monkeypatch.setenv(name, value)
    expected = {
        vcs.REVISION: SHA,
        vcs.SOURCE: "git",
        vcs.BRANCH: "42/merge",
        vcs.REPOSITORY: "https://github.com/acme/agent",
    }
    assert detect(source=clean_env / "agent.py") == expected
    # Built files are not tracked; the job's own checkout at that commit vouches for them.
    (clean_env / "built.py").write_text("")
    assert detect(source=clean_env / "built.py") == {**expected, vcs.SOURCE: "github_actions"}


def test_ci_variables_do_not_describe_code_from_elsewhere(clean_env, monkeypatch):
    for name, value in {**CI, "GITHUB_SHA": OTHER_SHA}.items():
        monkeypatch.setenv(name, value)
    (clean_env / "installed.py").write_text("")
    assert detect(source=clean_env / "installed.py") == {}
    _fake_repo(clean_env, origin="git@github.com:fork/agent.git")
    assert detect(source=clean_env / "agent.py") == {
        vcs.REVISION: SHA,
        vcs.SOURCE: "git",
        vcs.BRANCH: "main",
        vcs.REPOSITORY: "https://github.com/fork/agent",
    }


def test_precedence_release_then_declared_then_checkout_then_platform(clean_env, monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("RENDER_GIT_COMMIT", "b" * 40)
    source = clean_env / "agent.py"
    assert detect(source=source)[vcs.SOURCE] == "render"

    _fake_repo(clean_env, sha="a" * 40)
    assert detect(source=source)[vcs.REVISION] == "a" * 40

    declared = {vcs.REVISION: "c" * 40, vcs.REPOSITORY: "https://github.com/acme/agent"}
    expected = {**declared, vcs.SOURCE: "otel"}
    assert detect(source=source, declared=declared) == expected
    assert detect("v2.4.0", source=source, declared=declared) == expected
    assert detect(SHA, source=source, declared=declared) == {
        vcs.REVISION: SHA,
        vcs.SOURCE: "release",
    }


def test_a_repository_is_not_paired_with_a_commit_it_was_not_given_for(clean_env):
    url = "https://user:tok_secret@github.com/acme/agent.git"
    assert detect(SHA, declared={vcs.REPOSITORY: url, vcs.BRANCH: "main"}) == {
        vcs.REVISION: SHA,
        vcs.SOURCE: "release",
    }
    # Declared for the same commit, or with no commit at all.
    clean = "https://github.com/acme/agent"
    assert detect(SHA, declared={vcs.REVISION: SHA, vcs.REPOSITORY: url})[vcs.REPOSITORY] == clean
    assert detect(declared={vcs.REPOSITORY: url}) == {vcs.REPOSITORY: clean}


def test_repository_is_only_borrowed_from_a_checkout_at_the_same_commit(clean_env):
    _fake_repo(clean_env, origin="git@github.com:acme/agent.git")
    source = clean_env / "agent.py"
    assert detect(SHA, source=source)[vcs.REPOSITORY] == "https://github.com/acme/agent"
    assert detect(OTHER_SHA, source=source) == {vcs.REVISION: OTHER_SHA, vcs.SOURCE: "release"}


def test_auto_detection_can_be_turned_off_but_an_explicit_commit_still_applies(
    clean_env, monkeypatch
):
    _fake_repo(clean_env)
    monkeypatch.setenv("NEATLOGS_VCS_DETECT", "false")
    assert detect(source=clean_env / "agent.py") == {}
    assert detect(SHA) == {vcs.REVISION: SHA, vcs.SOURCE: "release"}


def test_git_files_are_read_without_a_git_binary(clean_env):
    _fake_repo(
        clean_env,
        packed=SHA,
        origin="https://x-access-token:ghs_secret@github.com/acme/agent.git",
        tracked=("src/agent/main.py",),
    )
    assert detect(source=clean_env / "src" / "agent" / "main.py") == {
        vcs.REVISION: SHA,
        vcs.SOURCE: "git",
        vcs.BRANCH: "main",
        vcs.REPOSITORY: "https://github.com/acme/agent",
    }


def test_linked_worktree(clean_env):
    main, checkout = clean_env / "main", clean_env / "wt"
    main.mkdir()
    checkout.mkdir()
    git_dir = _fake_repo(main, head=SHA + "\n", origin="git@github.com:acme/agent.git")
    worktree_git = git_dir / "worktrees" / "wt"
    worktree_git.mkdir(parents=True)
    (worktree_git / "HEAD").write_text("ref: refs/heads/feature\n")
    (worktree_git / "commondir").write_text("../..\n")
    (worktree_git / "index").write_bytes(_index("agent.py"))
    (git_dir / "refs" / "heads" / "feature").write_text(OTHER_SHA + "\n")
    (checkout / ".git").write_text(f"gitdir: {worktree_git}\n")
    (checkout / "agent.py").write_text("")
    assert detect(source=main / "agent.py")[vcs.REVISION] == SHA
    assert detect(source=checkout / "agent.py") == {
        vcs.REVISION: OTHER_SHA,
        vcs.SOURCE: "git",
        vcs.BRANCH: "feature",
        vcs.REPOSITORY: "https://github.com/acme/agent",
    }


def _run_app(path, code):
    """Execute ``code`` as the application file ``path``."""
    namespace = {"__name__": "app"}
    exec(compile(code, str(path), "exec"), namespace)
    return namespace


INIT = """
import neatlogs
neatlogs.init(api_key="test", instrumentations=[], disable_export=True,
              register_shutdown_handlers=False)
"""
CLIENT = """
import neatlogs
client = neatlogs.Client(api_key="test", workflow_name="w", disable_export=True)
"""


def test_setup_reads_the_repository_of_the_file_that_calls_it(clean_env, monkeypatch):
    from neatlogs._wrap_utils import get_neatlogs_provider

    app, elsewhere = clean_env / "app", clean_env / "elsewhere"
    for folder, sha in ((app, SHA), (elsewhere, OTHER_SHA)):
        folder.mkdir()
        _fake_repo(folder, sha=sha)
    monkeypatch.chdir(elsewhere)

    _run_app(app / "agent.py", INIT)
    assert get_neatlogs_provider().resource.attributes[vcs.REVISION] == SHA
    client = _run_app(app / "agent.py", CLIENT)["client"]
    try:
        assert client.tracer_provider.resource.attributes[vcs.REVISION] == SHA
    finally:
        client.shutdown()


@pytest.mark.skipif(shutil.which("git") is None, reason="git binary not installed")
def test_dirty_flag_reaches_the_root_span(clean_env, monkeypatch):
    def git(*args):
        subprocess.run(
            ["git", *args],
            cwd=clean_env,
            check=True,
            capture_output=True,
            env={
                **os.environ,
                "GIT_AUTHOR_NAME": "t",
                "GIT_AUTHOR_EMAIL": "t@example.com",
                "GIT_COMMITTER_NAME": "t",
                "GIT_COMMITTER_EMAIL": "t@example.com",
            },
        )

    git("init", "-q", "-b", "main")
    app = clean_env / "agent.py"
    app.write_text("print(1)\n")
    git("add", "agent.py")
    git("commit", "-q", "-m", "init")
    app.write_text("print(2)\n")

    from neatlogs._wrap_utils import get_neatlogs_provider

    _run_app(app, INIT)
    provider = get_neatlogs_provider()
    assert provider.resource.attributes[vcs.SOURCE] == "git"
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    deadline = time.time() + 5
    changed = []
    while len(changed) < 2 and time.time() < deadline:
        time.sleep(0.05)
        exporter.clear()
        with neatlogs.trace("root", kind="WORKFLOW"):
            with neatlogs.trace("child", kind="CHAIN"):
                pass
        changed = [s for s in exporter.get_finished_spans() if s.attributes.get(vcs.DIRTY)]
    assert {span.name for span in changed} == {"root", "child"}

    # A clean checkout is not reported: untracked files and later edits are not checked.
    git("checkout", "-q", "agent.py")
    (clean_env / "untracked.py").write_text("print(3)\n")
    identity = vcs.CommitIdentity(source_file=str(app))
    time.sleep(0.5)
    assert not identity.has_changes(identity.attributes({})[vcs.REVISION])


@pytest.mark.parametrize("mode", ["default", "client"])
def test_init_and_client_put_the_commit_on_the_resource(clean_env, monkeypatch, mode):
    from neatlogs._wrap_utils import get_neatlogs_provider

    monkeypatch.setenv("NEATLOGS_RELEASE", SHA)
    client = None
    try:
        if mode == "client":
            client = neatlogs.Client(api_key="test", workflow_name="vcs", disable_export=True)
            provider = client.tracer_provider
        else:
            neatlogs.init(
                api_key="test",
                instrumentations=[],
                disable_export=True,
                register_shutdown_handlers=False,
            )
            provider = get_neatlogs_provider()
        assert provider.resource.attributes[vcs.REVISION] == SHA
        assert provider.resource.attributes[vcs.SOURCE] == "release"
    finally:
        if client is not None:
            client.shutdown()


SECRET_URL = "https://user:tok_secret@github.com/acme/agent.git"


def _export(resource, attributes=None, identity=None):
    from neatlogs.core.media_exporter import TypedMediaSpanExporter

    sink = InMemorySpanExporter()
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(
        SimpleSpanProcessor(TypedMediaSpanExporter(sink, None, None, commit_identity=identity))
    )
    provider.get_tracer("app").start_span("s", attributes=attributes).end()
    return sink.get_finished_spans()[0]


def test_the_exporter_cleans_whatever_resource_a_span_carries():
    span = _export(
        Resource({vcs.REPOSITORY: SECRET_URL, "team": "support"}), {vcs.REPOSITORY: SECRET_URL}
    )
    assert dict(span.resource.attributes) == {
        vcs.REPOSITORY: "https://github.com/acme/agent",
        "team": "support",
    }
    assert span.attributes[vcs.REPOSITORY] == "https://github.com/acme/agent"

    span = _export(
        Resource({vcs.REPOSITORY: SECRET_URL, vcs.BRANCH: "main"}),
        identity=vcs.CommitIdentity(SHA, env={}),
    )
    assert dict(span.resource.attributes) == {vcs.REVISION: SHA, vcs.SOURCE: "release"}


@pytest.mark.parametrize("mode", ["init", "client"])
def test_a_tracer_the_application_created_earlier_is_cleaned_too(clean_env, monkeypatch, mode):
    from opentelemetry.exporter.otlp.proto.http import trace_exporter

    sent = []
    monkeypatch.delenv("NEATLOGS_DISABLE_EXPORT")
    monkeypatch.setattr(
        trace_exporter.OTLPSpanExporter,
        "export",
        lambda self, spans: sent.extend(spans) or trace_exporter.SpanExportResult.SUCCESS,
    )
    provider = TracerProvider(resource=Resource({vcs.REPOSITORY: SECRET_URL}))
    early = provider.get_tracer("neatlogs.early")
    options = {"api_key": "test", "workflow_name": "w", "tracer_provider": provider}
    client = None
    if mode == "client":
        client = neatlogs.Client(**options)
    else:
        neatlogs.init(instrumentations=[], register_shutdown_handlers=False, **options)
    early.start_span("early").end()
    (client or neatlogs).flush()
    if client:
        client.shutdown()
    resources = [dict(span.resource.attributes) for span in sent if span.name == "early"]
    assert resources and "tok_secret" not in json.dumps(resources, default=str)


# ---------------------------------------------------------------------------
# Call sites of auto-captured spans
# ---------------------------------------------------------------------------


def _compiled(path, source, name):
    namespace = {}
    exec(compile(source, path, "exec"), namespace)
    return namespace[name]


# Instrumentation code: lives in site-packages and starts the span itself.
_instrumented_call = _compiled(
    os.path.join(sysconfig.get_paths()["purelib"], "fakelib_nl", "client.py"),
    "def instrumented_call(tracer):\n"
    "    with tracer.start_as_current_span('openai.chat'):\n"
    "        pass\n",
    "instrumented_call",
)


@pytest.fixture
def auto_spans(monkeypatch):
    monkeypatch.delenv("NEATLOGS_CAPTURE_CODE_LOCATION", raising=False)
    monkeypatch.setattr(code_location, "_user_prefixes", ())

    def build():
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(NeatlogsSpanProcessor(own_all_spans=True))
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        return provider.get_tracer("openinference.instrumentation.openai"), exporter

    return build


def test_auto_captured_span_records_the_application_call_site(auto_spans):
    tracer, exporter = auto_spans()
    expected_line = inspect.currentframe().f_lineno + 1
    _instrumented_call(tracer)
    (span,) = exporter.get_finished_spans()
    assert span.attributes["code.file.path"] == "tests/unit/test_vcs_provenance.py"
    assert span.attributes["code.line.number"] == expected_line
    assert span.attributes["code.function.name"].endswith(
        "test_auto_captured_span_records_the_application_call_site"
    )
    assert span.attributes["code.namespace"] == __name__


def test_call_site_capture_can_be_turned_off(auto_spans, monkeypatch):
    monkeypatch.setenv("NEATLOGS_CAPTURE_CODE_LOCATION", "false")
    tracer, exporter = auto_spans()
    _instrumented_call(tracer)
    (span,) = exporter.get_finished_spans()
    assert "code.file.path" not in span.attributes


def test_turning_capture_off_covers_trace_and_span(monkeypatch, tracer_provider):
    from neatlogs._wrap_utils import set_neatlogs_provider

    exporter = InMemorySpanExporter()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    set_neatlogs_provider(tracer_provider)

    @neatlogs.span(kind="CHAIN")
    def decorated():
        pass

    @neatlogs.span(kind="MCP_TOOL")
    def decorated_tool():
        pass

    monkeypatch.setenv("NEATLOGS_CAPTURE_CODE_LOCATION", "false")
    with neatlogs.trace("inline", kind="WORKFLOW"):
        decorated()
        decorated_tool()
    spans = exporter.get_finished_spans()
    assert len(spans) == 3
    assert not [key for span in spans for key in span.attributes if "code." in key]


def test_explicit_location_is_not_replaced(auto_spans):
    tracer, exporter = auto_spans()
    with tracer.start_as_current_span("custom", attributes={"code.file.path": "handlers/dm.py"}):
        pass
    (span,) = exporter.get_finished_spans()
    assert span.attributes["code.file.path"] == "handlers/dm.py"
    assert "code.line.number" not in span.attributes


def test_app_installed_in_site_packages_is_found_once_registered(auto_spans):
    tracer, exporter = auto_spans()
    app_file = os.path.join(sysconfig.get_paths()["purelib"], "my_agent_app", "handlers.py")
    handle = _compiled(app_file, "def handle(call, tracer):\n    return call(tracer)\n", "handle")

    handle(_instrumented_call, tracer)
    first = exporter.get_finished_spans()[-1]
    assert first.attributes["code.file.path"] == "tests/unit/test_vcs_provenance.py"

    code_location.register_user_source(app_file)
    handle(_instrumented_call, tracer)
    second = exporter.get_finished_spans()[-1]
    assert second.attributes["code.file.path"] == "my_agent_app/handlers.py"
    assert second.attributes["code.line.number"] == 2


def test_neatlogs_and_opentelemetry_are_never_registered_as_application_code(monkeypatch):
    monkeypatch.setattr(code_location, "_user_prefixes", ())
    code_location.register_user_source(code_location.__file__)
    import opentelemetry.trace

    code_location.register_user_source(opentelemetry.trace.__file__)
    assert code_location._user_prefixes == ()


# ---------------------------------------------------------------------------
# File paths
# ---------------------------------------------------------------------------


def _location(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    attrs = code_location.source_file_attributes(str(path))
    return attrs[code_location.FILE_PATH], attrs.get(code_location.FILE_REVISION)


def test_a_path_in_a_repository_names_the_commit_that_tracks_it(clean_env):
    _fake_repo(clean_env, tracked=("social/dm_router.py",))
    assert _location(clean_env / "social" / "dm_router.py") == ("social/dm_router.py", SHA)
    assert _location(clean_env / "build" / "dm_router.py") == ("build/dm_router.py", None)


def test_a_path_without_a_repository_starts_at_the_application_folder(clean_env, monkeypatch):
    app = clean_env / "srv" / "app"
    (app / "services" / "dm").mkdir(parents=True)
    (app / "requirements.txt").touch()
    (app / "services" / "dm" / "pyproject.toml").touch()
    assert _location(app / "services" / "dm" / "router.py") == ("services/dm/router.py", None)

    # No project file: the import root, else the file name alone.
    plain = clean_env / "srv" / "plain"
    monkeypatch.syspath_prepend(str(plain))
    assert _location(plain / "social" / "router.py") == ("social/router.py", None)
    assert _location(clean_env / "srv" / "other" / "router.py") == ("router.py", None)


def test_a_path_does_not_start_at_the_home_folder(clean_env, monkeypatch):
    monkeypatch.setenv("HOME", str(clean_env))
    (clean_env / "requirements.txt").touch()
    assert _location(clean_env / "clients" / "acme" / "agent.py") == ("agent.py", None)


def test_an_installed_application_starts_at_site_packages():
    installed = os.path.join(sysconfig.get_paths()["purelib"], "my_app", "handlers.py")
    assert code_location.source_file_attributes(installed) == {
        code_location.FILE_PATH: "my_app/handlers.py"
    }


def test_turning_detection_off_leaves_the_path_unconfirmed(clean_env, monkeypatch):
    monkeypatch.setenv("NEATLOGS_VCS_DETECT", "false")
    _fake_repo(clean_env)
    assert _location(clean_env / "agent.py") == ("agent.py", None)


@pytest.mark.parametrize(
    "value", ["/srv/secret/agent.py", "../agent.py", "C:\\srv\\agent.py", "~/a.py"]
)
def test_the_exporter_never_sends_an_absolute_path(value):
    attributes = {key: value for key in ("code.file.path", "code.filepath", "code.namespace")}
    span = _export(Resource({}), {**attributes, "step": 1})
    expected = (
        {"code.file.path": "agent.py", "code.filepath": "agent.py"} if value[0] == "/" else {}
    )
    assert dict(span.attributes) == {**expected, "step": 1}


def test_an_explicit_path_is_not_confirmed_by_the_calling_file(tracer_provider):
    from neatlogs._wrap_utils import set_neatlogs_provider

    exporter = InMemorySpanExporter()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    set_neatlogs_provider(tracer_provider)

    with neatlogs.trace("inline", kind="WORKFLOW", **{"code.file.path": "handlers/dm.py"}):
        pass
    (span,) = exporter.get_finished_spans()
    assert span.attributes["code.file.path"] == "handlers/dm.py"
    assert code_location.FILE_REVISION not in span.attributes


def test_log_records_never_carry_an_absolute_path():
    from types import SimpleNamespace

    from neatlogs.core.media_exporter import TypedMediaLogExporter

    sent = []
    inner = SimpleNamespace(export=sent.extend)
    record = SimpleNamespace(body="hi", attributes={"code.filepath": "/srv/secret/agent.py"})
    TypedMediaLogExporter(inner, None, None).export([SimpleNamespace(log_record=record)])
    assert sent[0].log_record.attributes == {"code.filepath": "agent.py"}


@pytest.fixture
def committed_repo(tmp_path, monkeypatch):
    """A real repository with one committed file and one that is only staged."""
    if shutil.which("git") is None:
        pytest.skip("git binary not installed")
    monkeypatch.setattr(code_location, "_committed", {})

    def git(*args):
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        completed = subprocess.run(
            ["git", *identity, *args], cwd=tmp_path, check=True, capture_output=True, text=True
        )
        return completed.stdout.strip()

    git("init", "-q", "-b", "main")
    (tmp_path / "agent.py").write_text("")
    git("add", "agent.py")
    git("commit", "-q", "-m", "init")
    (tmp_path / "staged.py").write_text("")
    git("add", "staged.py")
    return tmp_path, git("rev-parse", "HEAD")


def _exported_location(path, release):
    span = _export(
        Resource({}),
        dict(code_location.source_file_attributes(str(path))),
        identity=vcs.CommitIdentity(release, env={}),
    )
    return span.attributes["code.file.path"], span.attributes.get(code_location.FILE_REVISION)


def test_only_a_file_in_the_exported_commit_is_confirmed(committed_repo):
    root, commit = committed_repo
    assert _exported_location(root / "agent.py", commit) == ("agent.py", commit)
    # In the index, but not in the commit the trace reports.
    assert vcs.read_checkout(str(root / "staged.py")).tracks_source
    assert _exported_location(root / "staged.py", commit) == ("staged.py", None)
    # In a commit, but not the one the trace reports.
    assert _exported_location(root / "agent.py", OTHER_SHA) == ("agent.py", None)


def test_a_file_is_not_confirmed_without_a_git_binary(committed_repo, monkeypatch):
    root, commit = committed_repo
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert _exported_location(root / "agent.py", commit) == ("agent.py", None)


def test_resource_attributes_follow_the_path_rules_too():
    resource = {"code.file.path": "/srv/secret/agent.py", code_location.FILE_REVISION: SHA, "n": 1}
    assert dict(_export(Resource(resource)).resource.attributes) == {
        "code.file.path": "agent.py",
        "n": 1,
    }
