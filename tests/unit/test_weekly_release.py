"""scripts/release/weekly.py and tag-release.sh against real git repositories."""

import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "release"
BOTH = ("bdist_wheel", "sdist")

pytestmark = pytest.mark.skipif(
    not all(map(shutil.which, ("bash", "git", "awk"))), reason="needs bash, git and awk"
)


class Repo:
    def __init__(self, root):
        self.work, self.remote = root / "work", root / "remote.git"
        subprocess.run(["git", "init", "-q", "--bare", self.remote], check=True)
        subprocess.run(["git", "init", "-q", "-b", "main", self.work], check=True)
        self.git("config", "user.name", "test")
        self.git("config", "user.email", "test@example.com")
        self.git("remote", "add", "origin", str(self.remote))
        shutil.copytree(SCRIPTS, self.work / "scripts" / "release")
        (self.work / "neatlogs").mkdir()
        self.release_commit("1.0.0")
        self.tag("v1.0.0")

    def git(self, *args):
        return subprocess.run(
            ["git", *args], cwd=self.work, check=True, text=True, capture_output=True
        ).stdout.strip()

    def commit(self, message):
        self.git("add", ".")
        self.git("commit", "-qm", message)
        self.git("push", "-q", "origin", "main")
        return self.git("rev-parse", "HEAD")

    def change_code(self, text):
        (self.work / "neatlogs" / "code.py").write_text(f"# {text}\n")
        return self.commit(text)

    def release_commit(self, version):
        (self.work / "pyproject.toml").write_text(
            f'[project]\nname = "neatlogs"\nversion = "{version}"\n'
        )
        (self.work / "uv.lock").write_text(
            f'[[package]]\nname = "neatlogs"\nversion = "{version}"\n'
        )
        return self.commit(f"release {version}")

    def tag(self, name, commit="HEAD", force=False):
        extra = ["--force"] if force else []
        self.git("tag", "-a", *extra, name, "-m", name, commit)
        self.git("push", "-q", *extra, "origin", f"refs/tags/{name}")

    def remote_tag(self, name):
        lines = self.git("ls-remote", "--tags", "origin", f"refs/tags/{name}^{{}}").split()
        return lines[0] if lines else None

    def plan(self, published, files=BOTH):
        """Plan while PyPI's newest version is `published` with these files."""
        path = self.work / "scripts" / "release" / "weekly.py"
        spec = importlib.util.spec_from_file_location("weekly_under_test", path)
        weekly = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(weekly)
        releases = {published: [{"packagetype": kind} for kind in files]}
        weekly.registry = lambda: (published, "2026-01-01T00:00:00Z", releases)
        return weekly.plan(apply=False)

    def tag_release(self, tag, commit):
        return subprocess.run(
            ["bash", "scripts/release/tag-release.sh", tag, commit, "Release"],
            cwd=self.work,
            text=True,
            capture_output=True,
        )


@pytest.fixture
def repo(tmp_path):
    return Repo(tmp_path)


def test_unreleased_code_asks_for_a_version_bump(repo):
    repo.change_code("new")
    plan = repo.plan("1.0.0")
    assert (plan["action"], plan["version"], plan["bump"]) == ("publish", "1.0.1", True)


def test_nothing_to_release(repo):
    assert repo.plan("1.0.0")["action"] == "skip"


def test_a_merged_version_is_built_from_the_merged_commit(repo):
    merged = repo.release_commit("1.0.1")
    plan = repo.plan("1.0.0")
    assert (plan["version"], plan["bump"], plan["source"]) == ("1.0.1", False, merged)


def test_a_retry_uses_the_tagged_commit_after_main_moves(repo):
    released = repo.release_commit("1.0.1")
    repo.tag("v1.0.1")
    repo.change_code("later work")
    plan = repo.plan("1.0.0")
    assert (plan["version"], plan["bump"], plan["source"]) == ("1.0.1", False, released)


@pytest.mark.parametrize("uploaded", BOTH)
def test_a_half_finished_upload_is_retried_from_its_tag(repo, uploaded):
    released = repo.release_commit("1.0.1")
    repo.tag("v1.0.1")
    repo.change_code("later work")
    plan = repo.plan("1.0.1", files=[uploaded])
    assert plan["action"] == "publish"
    assert (plan["version"], plan["bump"], plan["source"]) == ("1.0.1", False, released)


def test_a_half_finished_upload_without_a_tag_is_an_error(repo):
    repo.release_commit("1.0.1")
    with pytest.raises(ValueError, match="no tag to finish it from"):
        repo.plan("1.0.1", files=["sdist"])


def test_tags_the_given_commit_even_when_main_has_moved(repo):
    released = repo.release_commit("1.0.1")
    repo.change_code("later work")
    assert repo.tag_release("v1.0.1", released).returncode == 0
    assert repo.remote_tag("v1.0.1") == released
    assert repo.tag_release("v1.0.1", released).returncode == 0, "a rerun is safe"


def test_refuses_a_tag_that_moved_after_planning(repo):
    repo.release_commit("1.0.1")
    repo.tag("v1.0.1")
    source = repo.plan("1.0.0")["source"]
    moved = repo.change_code("not what was built")
    repo.tag("v1.0.1", moved, force=True)
    result = repo.tag_release("v1.0.1", source)
    assert result.returncode == 1
    assert "was built and tested" in result.stderr
    assert repo.remote_tag("v1.0.1") == moved, "the tag is left for a person to check"


def test_refuses_a_tag_that_moved_only_on_the_remote(repo):
    released = repo.release_commit("1.0.1")
    repo.tag("v1.0.1")
    moved = repo.change_code("not what was built")
    repo.git("push", "-q", "--force", "origin", f"{moved}:refs/tags/v1.0.1")
    assert repo.tag_release("v1.0.1", released).returncode == 1


@pytest.mark.parametrize("commit", ["v1.0.0", "HEAD", ""])
def test_tags_only_a_full_commit_sha(repo, commit):
    assert repo.tag_release("v1.0.1", commit).returncode == 1
    assert repo.remote_tag("v1.0.1") is None


def test_refuses_a_commit_that_is_not_on_main(repo):
    repo.git("checkout", "-qb", "side")
    (repo.work / "neatlogs" / "code.py").write_text("# unreviewed\n")
    repo.git("add", ".")
    repo.git("commit", "-qm", "unreviewed")
    side = repo.git("rev-parse", "HEAD")
    repo.git("checkout", "-q", "main")
    assert repo.tag_release("v1.0.1", side).returncode == 1
    assert repo.remote_tag("v1.0.1") is None
