"""The publish job's upload and verify steps, run from the workflow against a fake PyPI."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "weekly-release.yml"
WHEEL, SDIST = "neatlogs-1.0.1-py3-none-any.whl", "neatlogs-1.0.1.tar.gz"
TESTED = {WHEEL: "tested wheel", SDIST: "tested sdist"}

FAKE_CURL = """#!/usr/bin/env bash
out=""
while [ $# -gt 0 ]; do
  if [ "$1" = --output ]; then out=$2; shift; fi
  shift
done
if [ -n "$out" ]; then cp "$PYPI_JSON" "$out"; printf '%s' "$PYPI_STATUS"; exit; fi
[ "$PYPI_STATUS" = 200 ] && cat "$PYPI_JSON"
"""

pytestmark = pytest.mark.skipif(
    not all(map(shutil.which, ("bash", "jq"))), reason="needs bash and jq"
)


def digest(content):
    return hashlib.sha256(content.encode()).hexdigest()


class PublishJob:
    def __init__(self, root):
        self.root, self.dist, self.bin = root, root / "dist", root / "bin"
        self.dist.mkdir()
        self.bin.mkdir()
        for name, content in TESTED.items():
            (self.dist / name).write_text(content)
        self.fake("curl", FAKE_CURL)
        self.fake("sleep", "#!/usr/bin/env bash\n")
        if sys.platform == "darwin":  # its own sha256sum has no --strict
            self.fake("sha256sum", '#!/usr/bin/env bash\nexec shasum -a 256 "$@"\n')

    def fake(self, name, script):
        (self.bin / name).write_text(script)
        (self.bin / name).chmod(0o755)

    def run(self, step, on_pypi, status=None):
        steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["publish"]["steps"]
        script = next(item["run"] for item in steps if item.get("name") == step)
        urls = [
            {"filename": name, "digests": {"sha256": digest(text)}}
            for name, text in on_pypi.items()
        ]
        (self.root / "fake-pypi.json").write_text(json.dumps({"urls": urls}))
        return subprocess.run(
            ["bash", "-c", script],
            cwd=self.root,
            text=True,
            capture_output=True,
            env={
                **os.environ,
                "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}",
                "CHECKSUMS": "\n".join(f"{digest(text)}  {name}" for name, text in TESTED.items()),
                "RELEASE_VERSION": "1.0.1",
                "RUNNER_TEMP": str(self.root),
                "GITHUB_OUTPUT": str(self.root / "output"),
                "PYPI_JSON": str(self.root / "fake-pypi.json"),
                "PYPI_STATUS": status or ("200" if on_pypi else "404"),
            },
        )

    def prepare_upload(self, on_pypi, status=None):
        return self.run("Keep only the tested files that PyPI does not have yet", on_pypi, status)

    def verify(self, on_pypi):
        return self.run("Verify that PyPI has exactly the tested files", on_pypi)

    def to_upload(self):
        return {path.name for path in self.dist.iterdir()}


@pytest.fixture
def job(tmp_path):
    return PublishJob(tmp_path)


@pytest.mark.parametrize("on_pypi", [(), (WHEEL,), (SDIST,), (WHEEL, SDIST)])
def test_uploads_only_what_is_missing(job, on_pypi):
    result = job.prepare_upload({name: TESTED[name] for name in on_pypi})
    assert result.returncode == 0, result.stderr
    assert job.to_upload() == TESTED.keys() - set(on_pypi)
    files = (job.root / "output").read_text().strip().split("=")[1].strip()
    assert files == str(2 - len(on_pypi))


@pytest.mark.parametrize(
    "on_pypi",
    [
        {WHEEL: "another wheel"},
        {SDIST: "another sdist"},
        {WHEEL: TESTED[WHEEL], SDIST: "another sdist"},
        {"neatlogs-1.0.1-cp313-cp313-linux_x86_64.whl": "an extra wheel"},
    ],
)
def test_stops_when_pypi_has_a_file_that_was_not_tested(job, on_pypi):
    result = job.prepare_upload(on_pypi)
    assert result.returncode == 1
    assert "was not built and tested here" in result.stderr
    assert not (job.root / "output").exists(), "the upload step must not run"


def test_stops_when_a_tested_file_changed(job):
    (job.dist / WHEEL).write_text("changed after testing")
    assert job.prepare_upload({}).returncode != 0


def test_stops_when_pypi_cannot_answer(job):
    assert job.prepare_upload({}, status="503").returncode != 0


def test_accepts_exactly_the_tested_files(job):
    result = job.verify(dict(reversed(TESTED.items())))
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "on_pypi",
    [
        {},
        {WHEEL: TESTED[WHEEL]},
        {WHEEL: "another wheel", SDIST: TESTED[SDIST]},
        {**TESTED, "neatlogs-1.0.1-extra.whl": "an extra wheel"},
    ],
)
def test_rejects_anything_else(job, on_pypi):
    assert job.verify(on_pypi).returncode == 1
