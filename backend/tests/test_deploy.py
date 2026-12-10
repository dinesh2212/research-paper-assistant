"""Exercise the deployment timer without network access or a Docker daemon."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

TARGET = "2" * 40
JOBS = ["Backend (Python 3.12)", "Backend (Python 3.14)", "Frontend", "Docker images"]
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def deploy_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    shutil.copytree(ROOT / "deploy", tmp_path / "deploy")
    (tmp_path / ".env.prod").write_text("SITE_ADDRESS=demo.example.org\n")
    (tmp_path / "head").write_text("1" * 40)
    (tmp_path / "checks.json").write_text(
        json.dumps(
            {
                "total_count": len(JOBS),
                "check_runs": [
                    {"name": name, "status": "completed", "conclusion": "success"} for name in JOBS
                ],
            }
        )
    )
    commands = tmp_path / "bin"
    commands.mkdir()
    stub = """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
p = Path(os.environ["TEST_DEPLOY_REPO"])
args = sys.argv[1:]
name = Path(sys.argv[0]).name
if name == "git":
    if args[:2] == ["remote", "get-url"]:
        print("https://github.com/example/repo.git")
    elif args[0] == "rev-parse":
        print("2" * 40 if args[1].startswith("origin/") else (p / "head").read_text())
    elif args[0] == "checkout":
        (p / "head").write_text(args[-1])
elif name == "curl":
    if "check-runs" in args[-1]:
        print((p / "checks.json").read_text())
elif name == "docker":
    with (p / "docker.log").open("a") as out:
        out.write(json.dumps(args) + "\\n")
    if (p / "fail-build").exists():
        (p / "fail-build").unlink()
        sys.exit(1)
"""
    for name in ["git", "curl", "docker"]:
        command = commands / name
        command.write_text(stub)
        command.chmod(0o755)
    monkeypatch.setenv("TEST_DEPLOY_REPO", str(tmp_path))
    monkeypatch.setenv("PATH", f"{commands}{os.pathsep}{os.environ['PATH']}")
    return tmp_path


def tick(repo: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "deploy/auto-deploy.sh"], cwd=repo, capture_output=True, text=True, timeout=10
    )


def test_timer_retries_failed_build_even_when_head_already_matches(deploy_repo: Path) -> None:
    (deploy_repo / "fail-build").touch()
    assert tick(deploy_repo).returncode != 0
    assert (deploy_repo / "head").read_text() == TARGET
    marker = deploy_repo / "data/.deployed-commit"
    assert not marker.exists()

    assert tick(deploy_repo).returncode == 0
    assert marker.read_text().strip() == TARGET
    before = (deploy_repo / "docker.log").read_text()
    assert tick(deploy_repo).returncode == 0
    assert (deploy_repo / "docker.log").read_text() == before


@pytest.mark.parametrize(
    "problem", ["empty", "pending", "failed", "skipped", "neutral", "missing", "truncated"]
)
def test_timer_waits_for_all_complete_green_checks(deploy_repo: Path, problem: str) -> None:
    path = deploy_repo / "checks.json"
    checks = json.loads(path.read_text())
    if problem == "empty":
        checks = {"total_count": 0, "check_runs": []}
    elif problem == "pending":
        checks["check_runs"][0]["status"] = "in_progress"
    elif problem == "failed":
        checks["check_runs"][0]["conclusion"] = "failure"
    elif problem in {"skipped", "neutral"}:
        checks["check_runs"][0]["conclusion"] = problem
    elif problem == "missing":
        checks["check_runs"].pop()
        checks["total_count"] -= 1
    else:
        checks["total_count"] += 1
    path.write_text(json.dumps(checks))
    assert tick(deploy_repo).returncode == 0
    assert not (deploy_repo / "docker.log").exists()
    assert not (deploy_repo / "data/.deployed-commit").exists()
