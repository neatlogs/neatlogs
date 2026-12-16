"""Which commit of the application's own repository this process is running.

Sources, first match wins:

1. an explicit ``release`` that is a full commit SHA;
2. ``vcs.*`` attributes the application set on the resource itself;
3. the checkout that tracks the source file which set up the SDK;
4. a hosting platform's commit variable, or a CI platform's when the code runs
   inside a checkout at that commit. Both need the platform's marker variable.

Nothing is sent when none applies: the working directory says where a process
was started, not which code it runs. A branch or repository is only sent with
the commit it was read with, or when another source names the same commit.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Mapping,
    NamedTuple,
    Optional,
    Set,
    Tuple,
    Union,
)
from urllib.parse import urlsplit

REVISION = "vcs.ref.head.revision"
BRANCH = "vcs.ref.head.name"
REPOSITORY = "vcs.repository.url.full"
DIRTY = "neatlogs.vcs.dirty"
SOURCE = "neatlogs.vcs.source"
_DEPRECATED_REVISION = "vcs.repository.ref.revision"

_SHA = re.compile(r"^[0-9a-f]{40}$")
_SCP_REMOTE = re.compile(r"^(?:[^@/\s]+@)?([A-Za-z0-9.-]+):(?!//)(\S+)$")
_MAX_FILE_BYTES = 1 << 20
_GIT_TIMEOUT_S = 2.0
_MAX_RESOURCES = 64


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


def without_repository_credentials(attributes: Dict[str, Any]) -> Dict[str, Any]:
    """Span attributes whose repository URL, if any, is safe to export."""
    if REPOSITORY not in attributes:
        return attributes
    cleaned = {key: value for key, value in attributes.items() if key != REPOSITORY}
    repository = normalize_repository_url(attributes[REPOSITORY])
    return {**cleaned, REPOSITORY: repository} if repository else cleaned


def _join_url(*parts: Optional[str]) -> Optional[str]:
    if any(not part for part in parts):
        return None
    joined = "/".join(p.strip().strip("/") for p in parts if p)
    return normalize_repository_url(joined if "://" in joined else "https://" + joined)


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


# Their variables describe the job's repository, which may not be the running code.
_CI_PLATFORMS = frozenset(
    (
        "github_actions",
        "gitlab_ci",
        "circleci",
        "buildkite",
        "aws_codebuild",
        "bitbucket_pipelines",
        "azure_pipelines",
    )
)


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
        # On pull requests this is the merge commit, which is what CI checks out.
        _var("GITHUB_SHA"),
        _var("GITHUB_REF_NAME"),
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


def _is_tracked(git_dir: str, path: str) -> bool:
    """Whether the index of the checkout lists ``path`` (index formats 2 and 3)."""
    try:
        with open(os.path.join(git_dir, "index"), "rb") as handle:
            if handle.read(8) not in (b"DIRC\0\0\0\2", b"DIRC\0\0\0\3"):
                return False
            index = handle.read()
    except OSError:
        return False
    name = path.encode("utf-8", "surrogateescape")
    length = min(len(name), 0xFFF)
    start = index.find(name + b"\0")
    while start >= 4:
        # The 16-bit flags before a name end with its length; format 3 may add 16 more.
        for at in (start - 2, start - 4):
            if int.from_bytes(index[at : at + 2], "big") & 0xFFF == length:
                return True
        start = index.find(name + b"\0", start + 1)
    return False


class Checkout(NamedTuple):
    root: str
    attributes: Dict[str, Any]
    source_path: str
    tracks_source: bool


def read_checkout(source_file: Optional[str]) -> Optional[Checkout]:
    """The repository holding ``source_file``, read from ``.git`` files."""
    if not source_file:
        return None
    try:
        path = os.path.realpath(source_file)
        root, git_dir = _find_git_dir(os.path.dirname(path))
        if not root or not git_dir:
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
        source_path = os.path.relpath(path, root).replace(os.sep, "/")
        return Checkout(
            root,
            _attributes(sha, "git", branch=branch, repository=_origin_url(common_dir)),
            source_path,
            _is_tracked(git_dir, source_path),
        )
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


def auto_detect_enabled(env: Mapping[str, str]) -> bool:
    return (env.get("NEATLOGS_VCS_DETECT") or "").strip().lower() not in ("0", "false", "no")


class CommitIdentity:
    """The running commit, read once at setup and applied to exported resources."""

    def __init__(
        self,
        release: Optional[str] = None,
        *,
        source_file: Optional[str] = None,
        env: Optional[Mapping[str, str]] = None,
    ) -> None:
        env = os.environ if env is None else env
        self._release = valid_sha(release)
        self._checkout: Optional[Checkout] = None
        self._platform: Optional[Dict[str, Any]] = None
        self._changed = False
        self._resources: Dict[int, Tuple[Any, Any]] = {}
        try:
            if auto_detect_enabled(env):
                self._checkout = read_checkout(source_file)
                self._platform = _from_platform(env)
        except Exception:
            pass
        if self._checkout:
            threading.Thread(
                target=self._check_changes, name="neatlogs-vcs-dirty", daemon=True
            ).start()

    def _automatic(self) -> Optional[Dict[str, Any]]:
        checkout, platform = self._checkout, self._platform
        if checkout and checkout.tracks_source:
            return checkout.attributes
        if platform and (
            platform[SOURCE] not in _CI_PLATFORMS
            or (checkout and checkout.attributes[REVISION] == platform[REVISION])
        ):
            return platform
        return None

    def attributes(self, declared: Mapping[str, Any]) -> Dict[str, Any]:
        """``vcs.*`` values for a resource whose application set ``declared``."""
        # A source other than "otel" marks values an earlier setup of this SDK wrote.
        own = declared if declared.get(SOURCE) in (None, "otel") else {}
        details = {
            BRANCH: _text(own.get(BRANCH)),
            REPOSITORY: normalize_repository_url(own.get(REPOSITORY)),
        }
        declared_sha = valid_sha(own.get(REVISION)) or valid_sha(own.get(_DEPRECATED_REVISION))
        if self._release:
            found = _attributes(self._release, "release")
        elif declared_sha:
            found = _attributes(declared_sha, "otel")
        else:
            found = dict(self._automatic() or {})
        if not found:
            return {key: value for key, value in details.items() if value}
        sources = [{REVISION: declared_sha, **details}]
        sources.extend(
            source
            for source in (self._checkout and self._checkout.attributes, self._platform)
            if source
        )
        for source in sources:
            if source[REVISION] == found[REVISION]:
                for key in (BRANCH, REPOSITORY):
                    if source.get(key):
                        found.setdefault(key, source[key])
        return found

    def apply(self, resource: Any) -> Any:
        """``resource`` naming one commit with its own repository, without credentials."""
        cached = self._resources.get(id(resource))
        if cached and cached[0] is resource:
            return cached[1]
        from opentelemetry.sdk.resources import Resource

        attributes = dict(resource.attributes)
        found = self.attributes(attributes)
        attributes.pop(REPOSITORY, None)
        if REVISION in found:
            for key in (REVISION, _DEPRECATED_REVISION, BRANCH, SOURCE):
                attributes.pop(key, None)
        attributes.update(found)
        applied = (
            resource
            if attributes == dict(resource.attributes)
            else Resource(attributes, resource.schema_url)
        )
        if len(self._resources) < _MAX_RESOURCES:
            self._resources[id(resource)] = (resource, applied)
        return applied

    def has_changes(self, revision: Any) -> bool:
        """True once uncommitted changes to ``revision`` were seen at startup.

        False means "not known", never "clean": the check skips untracked files
        and does not see later edits.
        """
        return self._changed and revision == self._checkout.attributes[REVISION]

    def _check_changes(self) -> None:
        try:
            self._changed = _has_uncommitted_changes(
                self._checkout.root, self._checkout.attributes[REVISION]
            )
        except Exception:
            pass


def _git_env() -> Dict[str, str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env["GIT_OPTIONAL_LOCKS"] = "0"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_NO_LAZY_FETCH"] = "1"
    return env


def _run_git(root: str, *args: str) -> str:
    """Output of a git command; empty when git is missing, slow or refuses."""
    git = shutil.which("git")
    if not git:
        return ""
    try:
        completed = subprocess.run(
            [git, "-C", root, *args],
            capture_output=True,
            env=_git_env(),
            timeout=_GIT_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return ""
    return completed.stdout.decode("utf-8", "replace") if completed.returncode == 0 else ""


def files_in_commit(root: str, sha: str, paths: Iterable[str]) -> Set[str]:
    """Which of ``paths`` the commit itself holds; the index may list others."""
    listed = _run_git(root, "ls-tree", "--full-tree", "--name-only", "-z", sha, "--", *paths)
    return set(listed.split("\0")).intersection(paths)


def _has_uncommitted_changes(root: str, sha: str) -> bool:
    lines = _run_git(
        root, "status", "--porcelain=v2", "--branch", "--untracked-files=no"
    ).splitlines()
    return f"# branch.oid {sha}" in lines and any(
        line and not line.startswith("#") for line in lines
    )
