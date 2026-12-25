"""scripts/release/open-release-pr.sh against a real git remote and a fake gh."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "release" / "open-release-pr.sh"
BRANCH = "release-app/v1.0.1"

FAKE_GH = """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$GH_LOG"
case "$1 $2" in
  "pr list") [[ " $* " == *" --head "* ]] && cat "$GH_HEAD" || cat "$GH_OPEN" ;;
  "pr create") echo "https://github.com/neatlogs/neatlogs/pull/9"; exit "${GH_CREATE_EXIT:-0}" ;;
esac
"""

pytestmark = pytest.mark.skipif(
    not all(map(shutil.which, ("bash", "git", "jq"))), reason="needs bash, git and jq"
)


def pull_request(number, state="OPEN", branch=BRANCH, fork=False):
    return {
        "number": number,
        "state": state,
        "url": f"https://github.com/neatlogs/neatlogs/pull/{number}",
        "headRefName": branch,
        "isCrossRepository": fork,
    }


class Repo:
    def __init__(self, root):
        self.work, self.remote, self.root = root / "work", root / "remote.git", root
        subprocess.run(["git", "init", "-q", "--bare", self.remote], check=True)
        subprocess.run(["git", "init", "-q", "-b", "main", self.work], check=True)
        self.git("config", "user.name", "test")
        self.git("config", "user.email", "test@example.com")
        self.git("remote", "add", "origin", str(self.remote))
        (self.work / "version.txt").write_text("1.0.0\n")
        (self.work / "code.txt").write_text("code\n")
        self.git("add", ".")
        self.git("commit", "-qm", "start")
        self.git("push", "-q", "origin", "main")
        (self.work / "version.txt").write_text("1.0.1\n")
        gh = root / "bin" / "gh"
        gh.parent.mkdir()
        gh.write_text(FAKE_GH)
        gh.chmod(0o755)

    def git(self, *args):
        return subprocess.run(
            ["git", *args], cwd=self.work, check=True, text=True, capture_output=True
        ).stdout.strip()

    def remote_branches(self):
        lines = self.git("ls-remote", "--heads", "origin").splitlines()
        return {line.split("refs/heads/")[1]: line.split()[0] for line in lines}

    def run(self, head=(), others=(), **env):
        (self.root / "head.json").write_text(json.dumps(list(head)))
        (self.root / "open.json").write_text(json.dumps(list(others)))
        self.log = self.root / "gh.log"
        self.log.write_text("")
        return subprocess.run(
            ["bash", SCRIPT, BRANCH, "chore(release): 1.0.1", "body", "version.txt"],
            cwd=self.work,
            text=True,
            capture_output=True,
            env={
                **os.environ,
                "PATH": f"{self.root / 'bin'}{os.pathsep}{os.environ['PATH']}",
                "GH_LOG": str(self.log),
                "GH_HEAD": str(self.root / "head.json"),
                "GH_OPEN": str(self.root / "open.json"),
                **env,
            },
        )

    def called(self, command):
        return [line for line in self.log.read_text().splitlines() if line.startswith(command)]


@pytest.fixture
def repo(tmp_path):
    return Repo(tmp_path)


def test_opens_a_pull_request_and_leaves_main_alone(repo):
    main = repo.remote_branches()["main"]
    result = repo.run()
    assert result.returncode == 0, result.stderr
    branches = repo.remote_branches()
    assert branches["main"] == main
    assert repo.git("diff", "--name-only", main, branches[BRANCH]) == "version.txt"
    assert len(repo.called("pr create")) == 1


def test_leaves_an_open_pull_request_alone(repo):
    result = repo.run(head=[pull_request(5)])
    assert result.returncode == 0, result.stderr
    assert [line.split()[1] for line in repo.called("pr")] == ["list"]
    assert BRANCH not in repo.remote_branches()


def test_removes_its_branch_when_the_pull_request_cannot_be_opened(repo):
    result = repo.run(GH_CREATE_EXIT="1")
    assert result.returncode == 1
    assert BRANCH not in repo.remote_branches()


def test_respects_a_pull_request_someone_closed(repo):
    result = repo.run(head=[pull_request(5, state="CLOSED")])
    assert result.returncode == 0
    assert "Reopen it to release" in result.stdout
    assert not repo.called("pr create")


def test_ignores_a_fork_that_uses_the_release_branch_name(repo):
    result = repo.run(head=[pull_request(5, fork=True)])
    assert result.returncode == 0, result.stderr
    assert len(repo.called("pr create")) == 1


def test_refuses_a_branch_it_did_not_create(repo):
    repo.git("push", "-q", "origin", f"main:refs/heads/{BRANCH}")
    result = repo.run()
    assert result.returncode == 1
    assert "exists without a pull request" in result.stderr
    assert not repo.called("pr create")


def test_refuses_changes_outside_the_release_files(repo):
    (repo.work / "code.txt").write_text("changed\n")
    result = repo.run()
    assert result.returncode != 0
    assert BRANCH not in repo.remote_branches()


def test_closes_only_older_release_pull_requests(repo):
    result = repo.run(
        others=[
            pull_request(9),
            pull_request(4, branch="release-app/v1.0.0"),
            pull_request(3, branch="release-app/v0.9.0", fork=True),
            pull_request(2, branch="feature/x"),
        ]
    )
    assert result.returncode == 0, result.stderr
    assert [line.split()[2] for line in repo.called("pr close")] == ["4"]
