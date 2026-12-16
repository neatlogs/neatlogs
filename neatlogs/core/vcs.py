"""Which commit of the application's own repository this process is running.

Sources, first match wins: an explicit ``release`` that is a full commit SHA
(``init(release=...)`` / ``NEATLOGS_RELEASE``), ``OTEL_RESOURCE_ATTRIBUTES``,
a hosting or CI platform's commit variable (trusted only when that platform's
own marker variable is set), then the ``.git`` directory above the working
directory. Values go on the OTel resource under the ``vcs.*`` names.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
from typing import Any, Callable, Dict, Mapping, Optional, Tuple, Union
from urllib.parse import urlsplit

REVISION = "vcs.ref.head.revision"
BRANCH = "vcs.ref.head.name"
REPOSITORY = "vcs.repository.url.full"
DIRTY = "neatlogs.vcs.dirty"
SOURCE = "neatlogs.vcs.source"

_SHA = re.compile(r"^[0-9a-f]{40}$")
_SCP_REMOTE = re.compile(r"^(?:[^@/\s]+@)?([A-Za-z0-9.-]+):(?!//)(\S+)$")
_MAX_FILE_BYTES = 1 << 20
_DIRTY_TIMEOUT_S = 2.0

_dirty_lock = threading.Lock()
_dirty_checks: Dict[Tuple[str, str], Optional[bool]] = {}


def valid_sha(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower()
    return cleaned if _SHA.match(cleaned) else None


def _text(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned if cleaned and len(cleaned) <= 1024 else None


def normalize_repository_url(raw: Any) -> Optional[str]:
    """Return ``https://host/path`` with credentials, port and ``.git`` removed."""
    value = _text(raw)
    if value is None:
        return None
    if "://" in value:
        try:
            parts = urlsplit(value)
        except ValueError:
            return None
        if parts.scheme.lower() not in ("https", "http", "ssh", "git", "git+ssh"):
            return None
        host, path = parts.hostname, parts.path
    else:
        match = _SCP_REMOTE.match(value)
        if not match:
            return None
        host, path = match.group(1), match.group(2)
    path = (path or "").strip("/")
    if path.endswith(".git"):
        path = path[:-4]
    segments = path.split("/")
    if not host or not path or any(part in ("", ".", "..") for part in segments):
        return None
    return f"https://{host.lower()}/{path}"


def _marker_set(env: Mapping[str, str], name: str) -> bool:
    value = (env.get(name) or "").strip().lower()
    return bool(value) and value not in ("0", "false")


def _join_url(*parts: Optional[str]) -> Optional[str]:
    if any(not part for part in parts):
        return None
    joined = "/".join(p.strip().strip("/") for p in parts if p)
    return normalize_repository_url(joined if "://" in joined else "https://" + joined)


def _github_actions(env: Mapping[str, str]) -> Tuple[Optional[str], Optional[str]]:
    # On pull_request events GITHUB_SHA is a temporary merge commit: use the PR head.
    if env.get("GITHUB_EVENT_NAME", "").startswith("pull_request"):
        try:
            path = env.get("GITHUB_EVENT_PATH") or ""
            if path and os.path.getsize(path) <= _MAX_FILE_BYTES:
                with open(path, encoding="utf-8") as handle:
                    head = json.load(handle).get("pull_request", {}).get("head", {})
                return valid_sha(head.get("sha")), _text(env.get("GITHUB_HEAD_REF"))
        except Exception:
            pass
    return env.get("GITHUB_SHA"), _text(env.get("GITHUB_HEAD_REF")) or _text(
        env.get("GITHUB_REF_NAME")
    )


def _vercel_repository(env: Mapping[str, str]) -> Optional[str]:
    host = {"github": "github.com", "gitlab": "gitlab.com", "bitbucket": "bitbucket.org"}.get(
        (env.get("VERCEL_GIT_PROVIDER") or "").strip().lower()
    )
    return _join_url(host, env.get("VERCEL_GIT_REPO_OWNER"), env.get("VERCEL_GIT_REPO_SLUG"))


def _strip_heads(ref: Optional[str]) -> Optional[str]:
    ref = _text(ref)
    return ref[len("refs/heads/") :] if ref and ref.startswith("refs/heads/") else ref


_Field = Callable[[Mapping[str, str]], Optional[str]]


def _var(name: str) -> _Field:
    return lambda env: env.get(name)


def _repo(name: str) -> _Field:
    return lambda env: normalize_repository_url(env.get(name))


# (source, marker variable(s), commit, branch, repository)
_PLATFORMS: Tuple[
    Tuple[str, Union[str, Tuple[str, ...]], _Field, Optional[_Field], Optional[_Field]], ...
] = (
    (
        "vercel",
        "VERCEL",
        _var("VERCEL_GIT_COMMIT_SHA"),
        _var("VERCEL_GIT_COMMIT_REF"),
        _vercel_repository,
    ),
    ("netlify", "NETLIFY", _var("COMMIT_REF"), _var("BRANCH"), _repo("REPOSITORY_URL")),
    (
        "railway",
        ("RAILWAY_ENVIRONMENT_NAME", "RAILWAY_ENVIRONMENT"),
        _var("RAILWAY_GIT_COMMIT_SHA"),
        _var("RAILWAY_GIT_BRANCH"),
        lambda env: _join_url(
            "github.com", env.get("RAILWAY_GIT_REPO_OWNER"), env.get("RAILWAY_GIT_REPO_NAME")
        ),
    ),
    ("render", "RENDER", _var("RENDER_GIT_COMMIT"), _var("RENDER_GIT_BRANCH"), None),
    (
        "heroku",
        "DYNO",
        lambda env: valid_sha(env.get("HEROKU_BUILD_COMMIT")) or env.get("HEROKU_SLUG_COMMIT"),
        None,
        None,
    ),
    ("aws_amplify", "AWS_APP_ID", _var("AWS_COMMIT_ID"), _var("AWS_BRANCH"), None),
    (
        "cloudflare_workers",
        "WORKERS_CI",
        _var("WORKERS_CI_COMMIT_SHA"),
        _var("WORKERS_CI_BRANCH"),
        None,
    ),
    ("cloudflare_pages", "CF_PAGES", _var("CF_PAGES_COMMIT_SHA"), _var("CF_PAGES_BRANCH"), None),
    (
        "github_actions",
        "GITHUB_ACTIONS",
        lambda env: _github_actions(env)[0],
        lambda env: _github_actions(env)[1],
        lambda env: _join_url(env.get("GITHUB_SERVER_URL"), env.get("GITHUB_REPOSITORY")),
    ),
    # CI_REPOSITORY_URL embeds the job token; CI_PROJECT_URL does not.
    (
        "gitlab_ci",
        "GITLAB_CI",
        _var("CI_COMMIT_SHA"),
        _var("CI_COMMIT_REF_NAME"),
        _repo("CI_PROJECT_URL"),
    ),
    (
        "circleci",
        "CIRCLECI",
        _var("CIRCLE_SHA1"),
        _var("CIRCLE_BRANCH"),
        _repo("CIRCLE_REPOSITORY_URL"),
    ),
    (
        "buildkite",
        "BUILDKITE",
        _var("BUILDKITE_COMMIT"),
        _var("BUILDKITE_BRANCH"),
        _repo("BUILDKITE_REPO"),
    ),
    (
        "aws_codebuild",
        "CODEBUILD_BUILD_ID",
        _var("CODEBUILD_RESOLVED_SOURCE_VERSION"),
        lambda env: _strip_heads(env.get("CODEBUILD_WEBHOOK_HEAD_REF")),
        _repo("CODEBUILD_SOURCE_REPO_URL"),
    ),
    (
        "bitbucket_pipelines",
        "BITBUCKET_BUILD_NUMBER",
        _var("BITBUCKET_COMMIT"),
        _var("BITBUCKET_BRANCH"),
        _repo("BITBUCKET_GIT_HTTP_ORIGIN"),
    ),
    (
        "azure_pipelines",
        "TF_BUILD",
        _var("BUILD_SOURCEVERSION"),
        _var("BUILD_SOURCEBRANCHNAME"),
        _repo("BUILD_REPOSITORY_URI"),
    ),
)


def _from_platform(env: Mapping[str, str]) -> Optional[Dict[str, Any]]:
    for source, markers, commit, branch, repository in _PLATFORMS:
        names = (markers,) if isinstance(markers, str) else markers
        if not any(_marker_set(env, name) for name in names):
            continue
        sha = valid_sha(commit(env))
        if not sha:
            continue
        return _attributes(
            sha,
            source,
            branch=_text(branch(env)) if branch else None,
            repository=repository(env) if repository else None,
        )
    return None


def _from_otel_resource_attributes() -> Optional[Dict[str, Any]]:
    try:
        from opentelemetry.sdk.resources import OTELResourceDetector

        attrs = OTELResourceDetector().detect().attributes
    except Exception:
        return None
    sha = valid_sha(attrs.get(REVISION)) or valid_sha(attrs.get("vcs.repository.ref.revision"))
    if not sha:
        return None
    return _attributes(
        sha,
        "otel",
        branch=_text(attrs.get(BRANCH)),
        repository=normalize_repository_url(attrs.get(REPOSITORY)),
    )


def _read_small(path: str) -> Optional[str]:
    try:
        if os.path.getsize(path) > _MAX_FILE_BYTES:
            return None
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError:
        return None


def _find_git_dir(start: str) -> Tuple[Optional[str], Optional[str]]:
    """Return (work tree root, git dir) for the repository containing ``start``."""
    current = os.path.abspath(start)
    while True:
        candidate = os.path.join(current, ".git")
        if os.path.isdir(candidate):
            return current, candidate
        if os.path.isfile(candidate):
            content = _read_small(candidate) or ""
            if content.startswith("gitdir:"):
                target = content[len("gitdir:") :].strip()
                return current, os.path.normpath(os.path.join(current, target))
            return None, None
        parent = os.path.dirname(current)
        if parent == current:
            return None, None
        current = parent


def _common_dir(git_dir: str) -> str:
    pointer = _read_small(os.path.join(git_dir, "commondir"))
    if pointer and pointer.strip():
        return os.path.normpath(os.path.join(git_dir, pointer.strip()))
    return git_dir


def _resolve_ref(git_dir: str, common_dir: str, ref: str) -> Optional[str]:
    if ".." in ref.split("/"):
        return None
    for base in (git_dir, common_dir):
        value = _read_small(os.path.join(base, ref))
        if value is not None:
            return valid_sha(value)
    packed = _read_small(os.path.join(common_dir, "packed-refs")) or ""
    for line in packed.splitlines():
        parts = line.split(" ", 1)
        if len(parts) == 2 and parts[1].strip() == ref:
            return valid_sha(parts[0])
    return None


def _origin_url(common_dir: str) -> Optional[str]:
    config = _read_small(os.path.join(common_dir, "config")) or ""
    in_origin = False
    for raw in config.splitlines():
        line = raw.strip()
        if line.startswith("["):
            in_origin = re.sub(r"\s+", " ", line) == '[remote "origin"]'
            continue
        if in_origin:
            key, _, value = line.partition("=")
            if key.strip().lower() == "url":
                return normalize_repository_url(value.strip())
    return None


def read_local_git(start: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Read HEAD, branch and origin from ``.git`` files; no git binary needed."""
    try:
        root, git_dir = _find_git_dir(start or os.getcwd())
        if not git_dir:
            return None
        common_dir = _common_dir(git_dir)
        head = (_read_small(os.path.join(git_dir, "HEAD")) or "").strip()
        branch = None
        if head.startswith("ref:"):
            ref = head[len("ref:") :].strip()
            sha = _resolve_ref(git_dir, common_dir, ref)
            branch = _strip_heads(ref)
        else:
            sha = valid_sha(head)
        if not sha:
            return None
        attrs = _attributes(sha, "git", branch=branch, repository=_origin_url(common_dir))
        attrs["_root"] = root
        return attrs
    except Exception:
        return None


def _attributes(
    sha: str, source: str, *, branch: Optional[str] = None, repository: Optional[str] = None
) -> Dict[str, Any]:
    attrs: Dict[str, Any] = {REVISION: sha, SOURCE: source}
    if branch:
        attrs[BRANCH] = branch
    if repository:
        attrs[REPOSITORY] = repository
    return attrs


def _auto_detect_enabled(env: Mapping[str, str]) -> bool:
    return (env.get("NEATLOGS_VCS_DETECT") or "").strip().lower() not in ("0", "false", "no")


def detect(
    release: Optional[str] = None,
    *,
    env: Optional[Mapping[str, str]] = None,
    cwd: Optional[str] = None,
) -> Dict[str, Any]:
    """Resource attributes for the running commit; empty when none is found."""
    env = os.environ if env is None else env
    try:
        explicit = valid_sha(release)
        auto = _auto_detect_enabled(env)
        local = read_local_git(cwd) if auto else None
        if explicit:
            found = _attributes(explicit, "release")
        elif auto:
            found = _from_otel_resource_attributes() or _from_platform(env) or local
        else:
            found = None
        if not found:
            return {}
        if local and local[REVISION] == found[REVISION]:
            for key in (BRANCH, REPOSITORY):
                if key not in found and key in local:
                    found[key] = local[key]
            _start_dirty_check(local["_root"], found[REVISION])
        return {key: value for key, value in found.items() if not key.startswith("_")}
    except Exception:
        return {}


def _git_env() -> Dict[str, str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env["GIT_OPTIONAL_LOCKS"] = "0"
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _check_dirty(root: str, sha: str) -> None:
    result: Optional[bool] = None
    try:
        git = shutil.which("git")
        if git:
            completed = subprocess.run(
                [git, "-C", root, "status", "--porcelain=v2", "--branch", "--untracked-files=no"],
                capture_output=True,
                env=_git_env(),
                timeout=_DIRTY_TIMEOUT_S,
                check=False,
            )
            if completed.returncode == 0:
                lines = completed.stdout.decode("utf-8", "replace").splitlines()
                if f"# branch.oid {sha}" in lines:
                    result = any(line and not line.startswith("#") for line in lines)
    except Exception:
        result = None
    with _dirty_lock:
        _dirty_checks[(root, sha)] = result


def _start_dirty_check(root: str, sha: str) -> None:
    with _dirty_lock:
        if (root, sha) in _dirty_checks:
            return
        _dirty_checks[(root, sha)] = None
    threading.Thread(
        target=_check_dirty, args=(root, sha), name="neatlogs-vcs-dirty", daemon=True
    ).start()


def dirty(sha: Optional[str]) -> Optional[bool]:
    """Whether the work tree at ``sha`` had uncommitted changes; None if unknown."""
    if not sha:
        return None
    with _dirty_lock:
        for (_, checked_sha), value in _dirty_checks.items():
            if checked_sha == sha and value is not None:
                return value
    return None
