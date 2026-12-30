"""Tests for real Git clone into per-mission Scion/RAG, allowlisted pytest verifier, parallel DAG waves & Plan Approval Gate."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

from xgpu_harness.adapters import LlmCompletionResult
from xgpu_harness.app import build_default_service, create_app
from xgpu_harness.ports import InMemoryInfraProvider
from xgpu_harness.sandbox import MissionWorkspaceManager


class _ParallelProbeLlm:
    """Tracks max concurrency across simultaneous DAG agent calls."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.in_flight = 0
        self.max_in_flight = 0

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> LlmCompletionResult:
        with self._lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        time.sleep(0.12)
        with self._lock:
            self.in_flight -= 1
        return LlmCompletionResult(
            content="Parallel agent completed",
            model=model,
            provider="parallel-probe",
            prompt_tokens=15,
            completion_tokens=8,
            latency_ms=120.0,
        )


def _init_sample_git_repo(repo_dir: Path) -> Path:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "calculator.py").write_text(
        "def compute_tax(amount: float) -> float:\n    return round(amount * 0.23, 2)\n",
        encoding="utf-8",
    )
    (repo_dir / "test_calculator.py").write_text(
        "from calculator import compute_tax\n\ndef test_tax():\n    assert compute_tax(100.0) == 23.0\n",
        encoding="utf-8",
    )
    if shutil.which("git"):
        subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "ci@xgpu.local"], cwd=repo_dir, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "xgpu-ci"], cwd=repo_dir, check=True, capture_output=True)
        subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "initial"], cwd=repo_dir, check=True, capture_output=True)
    return repo_dir


def test_real_git_repo_clone_rag_index_real_pytest_verifier_and_plan_gate(tmp_path: Path):
    repo_dir = _init_sample_git_repo(tmp_path / "sample-repo")

    svc = build_default_service()
    assert isinstance(svc.infra, InMemoryInfraProvider)
    svc.infra.register_target(project_id=60, site="void-lab", target_kind="vm")
    app = create_app(service=svc, _defer_startup_check=True)
    app.state.mission_orchestrator.workspaces = MissionWorkspaceManager(tmp_path / "missions")
    client = TestClient(app)

    # Create mission cloning REAL git repo with Plan Approval Gate + REAL pytest verifier
    created = client.post(
        "/operations/execute",
        json={
            "operation_name": "harness.create_mission",
            "input": {
                "project_id": 60,
                "title": "Real Git Repo Mission",
                "objective": "Verify compute_tax behavior",
                "model": "qwen2.5-1.5b-gguf",
                "target_site": "void-lab",
                "repo_url": str(repo_dir),
                "verify_command": "pytest -q",
                "require_plan_approval": True,
                "tasks": [{"role": "auditor", "prompt": "Audit compute_tax in calculator.py"}],
            },
        },
    )
    assert created.status_code == 200, created.text
    m = created.json()["output"]
    mid = m["mission_id"]
    assert m["status"] == "AWAITING_APPROVAL"
    assert m["workspace"]["cloned_files"] >= 2

    # Per-mission RAG automatically indexed real cloned Python symbols!
    rag = client.post(
        "/operations/execute",
        json={"operation_name": "harness.mission_rag_query", "input": {"project_id": 60, "mission_id": mid, "query": "compute_tax"}},
    ).json()["output"]
    assert any("compute_tax" in h["text"] for h in rag["hits"])

    # Dispatching BEFORE plan approval MUST be rejected (422)
    blocked = client.post(
        "/operations/execute",
        json={"operation_name": "harness.dispatch_mission", "input": {"project_id": 60, "mission_id": mid}},
    )
    assert blocked.status_code == 422

    # Approve plan -> Dispatch -> Real pytest verifier passes!
    approved = client.post(
        "/operations/execute",
        json={"operation_name": "harness.approve_mission_plan", "input": {"project_id": 60, "mission_id": mid}},
    ).json()["output"]
    assert approved["status"] == "PLANNED"

    dispatched = client.post(
        "/operations/execute",
        json={"operation_name": "harness.dispatch_mission", "input": {"project_id": 60, "mission_id": mid}},
    )
    assert dispatched.status_code == 200, dispatched.text
    out = dispatched.json()["output"]
    assert out["status"] == "COMPLETED"
    assert out["verification"]["passed"] is True
    assert out["verification"]["command_result"]["exit_code"] == 0


def test_parallel_dag_wave_executes_independent_sibling_agents_concurrently(tmp_path: Path):
    svc = build_default_service()
    assert isinstance(svc.infra, InMemoryInfraProvider)
    svc.infra.register_target(project_id=61, site="void-lab", target_kind="vm")
    probe_llm = _ParallelProbeLlm()
    app = create_app(service=svc, llm=probe_llm, _defer_startup_check=True)
    app.state.mission_orchestrator.workspaces = MissionWorkspaceManager(tmp_path / "missions")
    client = TestClient(app)

    m = client.post(
        "/operations/execute",
        json={
            "operation_name": "harness.create_mission",
            "input": {
                "project_id": 61,
                "title": "Parallel DAG Test",
                "objective": "Run architect then 2 parallel coders then verifier",
                "model": "qwen2.5-1.5b-gguf",
                "target_site": "void-lab",
                "max_parallel_agents": 3,
                "max_repair_rounds": 0,
                "tasks": [
                    {"role": "architect", "prompt": "Design interfaces", "depends_on": []},
                    {"role": "coder-a", "prompt": "Implement module A", "depends_on": [1]},
                    {"role": "coder-b", "prompt": "Implement module B", "depends_on": [1]},
                    {"role": "verifier", "prompt": "Verify integration", "depends_on": [2, 3]},
                ],
            },
        },
    ).json()["output"]

    res = client.post(
        "/operations/execute",
        json={"operation_name": "harness.dispatch_mission", "input": {"project_id": 61, "mission_id": m["mission_id"]}},
    )
    assert res.status_code == 200, res.text
    assert res.json()["output"]["status"] == "COMPLETED"
    # coder-a and coder-b MUST have executed concurrently in wave 2!
    assert probe_llm.max_in_flight >= 2
