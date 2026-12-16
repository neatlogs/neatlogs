"""Commit provenance on the resource and call sites on auto-captured spans."""

import inspect
import json
import os
import shutil
import subprocess
import sysconfig
import time

import pytest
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


def _fake_repo(root, *, head="ref: refs/heads/main\n", refs=None, packed=None, origin=None):
    git_dir = root / ".git"
    (git_dir / "refs" / "heads").mkdir(parents=True)
    (git_dir / "HEAD").write_text(head)
    for name, sha in (refs or {}).items():
        path = git_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(sha + "\n")
    if packed:
        (git_dir / "packed-refs").write_text(
            "# pack-refs with: peeled fully-peeled sorted\n"
            + "".join(f"{sha} {ref}\n" for ref, sha in packed.items())
        )
    if origin:
        (git_dir / "config").write_text(
            '[core]\n\tbare = false\n[remote "origin"]\n'
            f"\turl = {origin}\n\tfetch = +refs/heads/*:refs/remotes/origin/*\n"
        )
    return git_dir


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
    assert vcs.detect() == {}

    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setenv("VERCEL_GIT_COMMIT_REF", "main")
    monkeypatch.setenv("VERCEL_GIT_PROVIDER", "github")
    monkeypatch.setenv("VERCEL_GIT_REPO_OWNER", "acme")
    monkeypatch.setenv("VERCEL_GIT_REPO_SLUG", "agent")
    assert vcs.detect() == {
        vcs.REVISION: SHA,
        vcs.SOURCE: "vercel",
        vcs.BRANCH: "main",
        vcs.REPOSITORY: "https://github.com/acme/agent",
    }


def test_gitlab_repository_never_comes_from_the_token_url(clean_env, monkeypatch):
    monkeypatch.setenv("GITLAB_CI", "true")
    monkeypatch.setenv("CI_COMMIT_SHA", SHA)
    monkeypatch.setenv("CI_REPOSITORY_URL", "https://gitlab-ci-token:secret@gitlab.com/g/agent.git")
    monkeypatch.setenv("CI_PROJECT_URL", "https://gitlab.com/g/agent")
    found = vcs.detect()
    assert found[vcs.REPOSITORY] == "https://gitlab.com/g/agent"
    assert "secret" not in json.dumps(found)


def test_github_pull_request_uses_the_head_commit_not_the_merge_commit(clean_env, monkeypatch):
    event = clean_env / "event.json"
    event.write_text(json.dumps({"pull_request": {"head": {"sha": SHA}}}))
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    monkeypatch.setenv("GITHUB_SHA", OTHER_SHA)
    monkeypatch.setenv("GITHUB_HEAD_REF", "fix/retry")
    monkeypatch.setenv("GITHUB_REF_NAME", "42/merge")
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_REPOSITORY", "acme/agent")
    assert vcs.detect() == {
        vcs.REVISION: SHA,
        vcs.SOURCE: "github_actions",
        vcs.BRANCH: "fix/retry",
        vcs.REPOSITORY: "https://github.com/acme/agent",
    }


def test_marked_platform_with_an_invalid_commit_falls_through(clean_env, monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("RENDER_GIT_COMMIT", "abc1234")
    monkeypatch.setenv("DYNO", "web.1")
    monkeypatch.setenv("HEROKU_SLUG_COMMIT", SHA)
    assert vcs.detect() == {vcs.REVISION: SHA, vcs.SOURCE: "heroku"}


def test_precedence_release_then_otel_then_platform_then_git(clean_env, monkeypatch):
    _fake_repo(clean_env, refs={"refs/heads/main": "a" * 40})
    assert vcs.detect()[vcs.SOURCE] == "git"

    monkeypatch.setenv("CIRCLECI", "true")
    monkeypatch.setenv("CIRCLE_SHA1", "b" * 40)
    assert vcs.detect()[vcs.REVISION] == "b" * 40

    monkeypatch.setenv(
        "OTEL_RESOURCE_ATTRIBUTES",
        f"vcs.ref.head.revision={'c' * 40},vcs.repository.url.full=https://github.com/acme/agent",
    )
    found = vcs.detect()
    assert (found[vcs.REVISION], found[vcs.SOURCE]) == ("c" * 40, "otel")
    assert found[vcs.REPOSITORY] == "https://github.com/acme/agent"

    assert vcs.detect("v2.4.0")[vcs.SOURCE] == "otel"
    assert vcs.detect(SHA) == {vcs.REVISION: SHA, vcs.SOURCE: "release"}


def test_auto_detection_can_be_turned_off_but_an_explicit_commit_still_applies(
    clean_env, monkeypatch
):
    _fake_repo(clean_env, refs={"refs/heads/main": "a" * 40})
    monkeypatch.setenv("NEATLOGS_VCS_DETECT", "false")
    assert vcs.detect() == {}
    assert vcs.detect(SHA) == {vcs.REVISION: SHA, vcs.SOURCE: "release"}


def test_git_files_are_read_without_a_git_binary(clean_env):
    _fake_repo(
        clean_env,
        packed={"refs/heads/main": SHA},
        origin="https://x-access-token:ghs_secret@github.com/acme/agent.git",
    )
    nested = clean_env / "src" / "agent"
    nested.mkdir(parents=True)
    assert vcs.detect(cwd=str(nested)) == {
        vcs.REVISION: SHA,
        vcs.SOURCE: "git",
        vcs.BRANCH: "main",
        vcs.REPOSITORY: "https://github.com/acme/agent",
    }


def test_detached_head_and_linked_worktree(clean_env):
    main = clean_env / "main"
    main.mkdir()
    git_dir = _fake_repo(main, head=SHA + "\n", origin="git@github.com:acme/agent.git")
    assert vcs.detect(cwd=str(main))[vcs.REVISION] == SHA

    worktree_git = git_dir / "worktrees" / "wt"
    worktree_git.mkdir(parents=True)
    (worktree_git / "HEAD").write_text("ref: refs/heads/feature\n")
    (worktree_git / "commondir").write_text("../..\n")
    (git_dir / "refs" / "heads" / "feature").write_text(OTHER_SHA + "\n")
    checkout = clean_env / "wt"
    checkout.mkdir()
    (checkout / ".git").write_text(f"gitdir: {worktree_git}\n")
    assert vcs.detect(cwd=str(checkout)) == {
        vcs.REVISION: OTHER_SHA,
        vcs.SOURCE: "git",
        vcs.BRANCH: "feature",
        vcs.REPOSITORY: "https://github.com/acme/agent",
    }


def test_platform_commit_borrows_repository_only_from_the_same_local_commit(clean_env, monkeypatch):
    _fake_repo(clean_env, refs={"refs/heads/main": SHA}, origin="git@github.com:acme/agent.git")
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("RENDER_GIT_COMMIT", SHA)
    assert vcs.detect()[vcs.REPOSITORY] == "https://github.com/acme/agent"
    monkeypatch.setenv("RENDER_GIT_COMMIT", OTHER_SHA)
    assert vcs.REPOSITORY not in vcs.detect()


def test_no_repository_and_no_variables_means_no_commit(clean_env):
    assert vcs.detect() == {}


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
    (clean_env / "agent.py").write_text("print(1)\n")
    git("add", "agent.py")
    git("commit", "-q", "-m", "init")
    (clean_env / "agent.py").write_text("print(2)\n")

    found = vcs.detect()
    sha = found[vcs.REVISION]
    deadline = time.time() + 5
    while vcs.dirty(sha) is None and time.time() < deadline:
        time.sleep(0.05)
    assert vcs.dirty(sha) is True

    neatlogs.init(
        api_key="test", instrumentations=[], disable_export=True, register_shutdown_handlers=False
    )
    from neatlogs._wrap_utils import get_neatlogs_provider

    provider = get_neatlogs_provider()
    assert provider.resource.attributes[vcs.REVISION] == sha
    assert provider.resource.attributes[vcs.SOURCE] == "git"
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    with neatlogs.trace("root", kind="WORKFLOW"):
        pass
    root = next(span for span in exporter.get_finished_spans() if span.name == "root")
    assert root.attributes[vcs.DIRTY] is True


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
    assert span.attributes["code.file.path"] == code_location.code_file_path(__file__)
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
    assert first.attributes["code.file.path"] == code_location.code_file_path(__file__)

    code_location.register_user_source(app_file)
    handle(_instrumented_call, tracer)
    second = exporter.get_finished_spans()[-1]
    assert second.attributes["code.file.path"] == code_location.code_file_path(app_file)
    assert second.attributes["code.line.number"] == 2


def test_neatlogs_and_opentelemetry_are_never_registered_as_application_code(monkeypatch):
    monkeypatch.setattr(code_location, "_user_prefixes", ())
    code_location.register_user_source(code_location.__file__)
    import opentelemetry.trace

    code_location.register_user_source(opentelemetry.trace.__file__)
    assert code_location._user_prefixes == ()
