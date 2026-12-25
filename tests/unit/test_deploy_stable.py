"""Exercise the deployment script without network access or real deployments."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def deployment(tmp_path):
    site = tmp_path / "website"
    shutil.copytree(ROOT / "website", site, ignore=shutil.ignore_patterns(".vercel"))
    state = tmp_path / "state"
    state.mkdir()
    commands = tmp_path / "bin"
    commands.mkdir()
    mock = commands / "mock"
    mock.write_text(
        f"#!{sys.executable}\n"
        + """import json, os, pathlib, sys
state = pathlib.Path(os.environ["MOCK_STATE"])
kind = pathlib.Path(sys.argv[0]).name
args = sys.argv[1:]
if kind == "sleep":
    sys.exit(0)
if kind == "python" and args == ["-m", "pip", "--version"]:
    sys.exit(0)
countfile = state / (kind + "-count")
count = int(countfile.read_text()) + 1 if countfile.exists() else 1
countfile.write_text(str(count))
if kind == "python":
    (state / "probe-args").write_text(json.dumps(args))
    sys.exit(1 if count <= int(os.environ.get("PROBE_FAILURES", "0")) else 0)
stage = pathlib.Path(args[args.index("--cwd") + 1])
(state / "requirements").write_text((stage / "requirements.txt").read_text())
(state / ("deploy-args-" + str(count))).write_text(json.dumps(args))
if count <= int(os.environ.get("DEPLOY_FAILURES", "0")):
    print(os.environ["DEPLOY_ERROR"])
    sys.exit(17)
"""
    )
    mock.chmod(0o755)
    for name in ("python", "vercel", "sleep"):
        (commands / name).symlink_to(mock)

    def run(**settings):
        env = os.environ.copy()
        for name in ("VERCEL_TOKEN", "VERCEL_ORG_ID", "VERCEL_PROJECT_ID"):
            env.pop(name, None)
        env.update(
            PATH=f"{commands}{os.pathsep}{env['PATH']}",
            MOCK_STATE=str(state),
            PYTHON_BIN=str(commands / "python"),
            VERCEL_BIN=str(commands / "vercel"),
            VERCEL_PROJECT_ID="test-project",
            GIT_SHA="1234567890abcdef",
            PYPI_WAIT_SECONDS="60",
            DEPLOY_MAX_ATTEMPTS="3",
            DEPLOY_RETRY_SECONDS="0",
            DEPLOY_ERROR=(
                "Because there is no version of openclatura[web]==0.4.6 "
                "and your project depends on openclatura[web]==0.4.6"
            ),
        )
        env.update(settings)
        result = subprocess.run(
            ["bash", str(site / "scripts/deploy_stable.sh"), "0.4.6"],
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result, state

    return run


def test_waits_for_downloadable_wheel(deployment):
    result, state = deployment(PROBE_FAILURES="2")
    assert result.returncode == 0, result.stderr
    assert (state / "python-count").read_text() == "3"
    assert (state / "vercel-count").read_text() == "1"
    args = json.loads((state / "probe-args").read_text())
    assert "download" in args and "--no-cache-dir" in args
    assert "https://pypi.org/simple" in args
    assert "openclatura[web]==0.4.6" in (state / "requirements").read_text()


def test_retries_remote_index_race_with_fresh_build(deployment):
    result, state = deployment(DEPLOY_FAILURES="2")
    assert result.returncode == 0, result.stdout
    assert (state / "vercel-count").read_text() == "3"
    assert "--force" not in json.loads((state / "deploy-args-1").read_text())
    assert "--force" in json.loads((state / "deploy-args-2").read_text())


def test_stops_after_retry_budget_and_preserves_exit_code(deployment):
    result, state = deployment(DEPLOY_FAILURES="9")
    assert result.returncode == 17
    assert (state / "vercel-count").read_text() == "3"


@pytest.mark.parametrize(
    "error",
    [
        "Error: Invalid token",
        "error: No solution found when resolving dependencies: incompatible rdkit",
        "Because there is no version of openclatura[web]==0.4.60 and ...",
        "Error: application build failed",
    ],
)
def test_does_not_retry_other_errors(deployment, error):
    result, state = deployment(DEPLOY_FAILURES="9", DEPLOY_ERROR=error)
    assert result.returncode == 17
    assert (state / "vercel-count").read_text() == "1"


def test_preserves_git_fallback_when_release_unavailable(deployment):
    result, state = deployment(PROBE_FAILURES="9", PYPI_WAIT_SECONDS="0")
    assert result.returncode == 0
    assert (state / "python-count").read_text() == "1"
    assert (
        "openclatura[web] @ git+https://github.com/lamalab-org/openclatura@1234567890abcdef"
        in (state / "requirements").read_text()
    )


def test_git_failure_is_not_retried_as_pypi_failure(deployment):
    result, state = deployment(PROBE_FAILURES="9", PYPI_WAIT_SECONDS="0", DEPLOY_FAILURES="9")
    assert result.returncode == 17
    assert (state / "vercel-count").read_text() == "1"
