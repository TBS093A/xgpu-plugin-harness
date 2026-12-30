"""Tests for Per-Mission Isolated RAG + Scion Sandbox, Conflict Predictor, Repair Loop, Async & Smart Model Tiering."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from xgpu_harness.app import build_default_service, create_app
from xgpu_harness.ports import InMemoryInfraProvider
from xgpu_harness.sandbox import MissionWorkspaceManager
from xgpu_harness.store import HarnessStore


def test_per_mission_isolated_rag_scion_conflict_predictor_repair_and_archive(tmp_path: Path):
    svc = build_default_service()
    assert isinstance(svc.infra, InMemoryInfraProvider)
    svc.infra.register_target(project_id=11, site="void-lab", target_kind="vm")
    store = HarnessStore(":memory:")
    app = create_app(service=svc, store=store, _defer_startup_check=True)
    app.state.mission_orchestrator.workspaces = MissionWorkspaceManager(tmp_path / "missions")
    client = TestClient(app)

    # Create 2 separate missions with DIFFERENT private seed files -> verify strict per-mission RAG isolation!
    m1 = client.post(
        "/operations/execute",
        json={
            "operation_name": "harness.create_mission",
            "input": {
                "project_id": 11,
                "title": "Alpha Scheduler Refactor",
                "objective": "Refactor priority queue and verify syntax",
                "model": "qwen2.5-1.5b-gguf",
                "fast_model": "qwen2.5-0.5b-gguf",
                "reasoning_model": "gemma-4-e4b",
                "target_site": "void-lab",
                "max_repair_rounds": 1,
                "seed_files": {
                    "scheduler/queue.py": "def pick_next_gpu_job(jobs):\n    return sorted(jobs)[0]\n",
                },
                "tasks": [
                    {
                        "role": "implementer",
                        "task_class": "code",
                        "prompt": "Update pick_next_gpu_job to handle empty queue",
                        "file_updates": {
                            "scheduler/queue.py": "def pick_next_gpu_job(jobs):\n    return sorted(jobs)[0] if jobs else None\n"
                        },
                    },
                    {
                        "role": "reviewer",
                        "task_class": "fast",
                        "depends_on": [1],
                        "prompt": "Check pick_next_gpu_job for edge cases",
                        "file_updates": {
                            "scheduler/queue.py": "def pick_next_gpu_job(jobs):\n    # reviewed\n    return sorted(jobs)[0] if jobs else None\n"
                        },
                    },
                ],
            },
        },
    ).json()["output"]

    m2 = client.post(
        "/operations/execute",
        json={
            "operation_name": "harness.create_mission",
            "input": {
                "project_id": 11,
                "title": "Beta Secret Mission",
                "objective": "Private billing module",
                "model": "qwen2.5-1.5b-gguf",
                "target_site": "void-lab",
                "seed_files": {"billing/ledger.py": "def calculate_invoice_secret_alpha():\n    return 42\n"},
            },
        },
    ).json()["output"]

    # Mission 1 RAG finds pick_next_gpu_job and NEVER sees Mission 2's billing secret!
    q1 = client.post(
        "/operations/execute",
        json={"operation_name": "harness.mission_rag_query", "input": {"project_id": 11, "mission_id": m1["mission_id"], "query": "pick_next_gpu_job"}},
    ).json()["output"]
    assert len(q1["hits"]) == 1
    assert "pick_next_gpu_job" in q1["hits"][0]["title"]

    q_leak = client.post(
        "/operations/execute",
        json={"operation_name": "harness.mission_rag_query", "input": {"project_id": 11, "mission_id": m1["mission_id"], "query": "calculate_invoice_secret_alpha"}},
    ).json()["output"]
    assert q_leak["hits"] == []

    # PLG03 capability harness.rag.query also supports per-mission mission_id!
    cap = client.post(
        "/capabilities/harness.rag.query",
        json={"project_id": 11, "mission_id": m1["mission_id"], "query": "pick_next_gpu_job"},
    )
    assert cap.status_code == 200 and len(cap.json()["hits"]) == 1

    # Dispatch Mission 1 -> Smart Tiering picks gemma-4-e4b for code & qwen2.5-0.5b-gguf for fast,
    # Scion commits changesets, Conflict Predictor detects reviewer touching implementer's file,
    # and incremental rag.db re-index reflects `# reviewed`!
    disp = client.post(
        "/operations/execute",
        json={"operation_name": "harness.dispatch_mission", "input": {"project_id": 11, "mission_id": m1["mission_id"]}},
    )
    assert disp.status_code == 200, disp.text
    dout = disp.json()["output"]
    assert dout["status"] == "COMPLETED"
    assert dout["verification"]["passed"] is True

    # Smart Model Tiering logged both reasoning & fast models in FinOps!
    finops = client.post("/operations/execute", json={"operation_name": "harness.finops_summary", "input": {"project_id": 11}}).json()["output"]
    used_models = {row["model"] for row in finops["by_model"]}
    assert "gemma-4-e4b" in used_models
    assert "qwen2.5-0.5b-gguf" in used_models

    # Scion Patch Export shows unified diff + Conflict Predictor flag + Agent Memory lessons
    patch = client.post(
        "/operations/execute",
        json={"operation_name": "harness.mission_export_patch", "input": {"project_id": 11, "mission_id": m1["mission_id"]}},
    ).json()["output"]
    assert "scheduler/queue.py" in patch["unified_diff"]
    assert "# reviewed" in patch["unified_diff"]
    assert any(cs["conflicts_detected"] for cs in patch["changesets"])
    assert len(patch["agent_memory"]["lessons"]) >= 2

    # Archive & clean up ephemeral per-mission RAG + Scion files while preserving patch durably!
    arch = client.post(
        "/operations/execute",
        json={"operation_name": "harness.archive_mission", "input": {"project_id": 11, "mission_id": m1["mission_id"]}},
    ).json()["output"]
    assert arch["sandbox_cleaned"] is True
    assert not (tmp_path / "missions" / m1["mission_id"]).exists()
    # Export after cleanup still returns archived unified diff!
    archived_patch = client.post(
        "/operations/execute",
        json={"operation_name": "harness.mission_export_patch", "input": {"project_id": 11, "mission_id": m1["mission_id"]}},
    ).json()["output"]
    assert "# reviewed" in archived_patch["unified_diff"]
    assert m2["mission_id"] != m1["mission_id"]


def test_async_background_dispatch_pause_resume_and_autonomous_repair(tmp_path: Path):
    svc = build_default_service()
    assert isinstance(svc.infra, InMemoryInfraProvider)
    svc.infra.register_target(project_id=12, site="void-lab", target_kind="vm")
    app = create_app(service=svc, _defer_startup_check=True)
    app.state.mission_orchestrator.workspaces = MissionWorkspaceManager(tmp_path / "missions")
    client = TestClient(app)

    # Seed broken Python syntax so Autonomous Repair loop triggers!
    m = client.post(
        "/operations/execute",
        json={
            "operation_name": "harness.create_mission",
            "input": {
                "project_id": 12,
                "title": "Broken Syntax Repair",
                "objective": "Detect broken Python file and run repair round",
                "model": "qwen2.5-1.5b-gguf",
                "target_site": "void-lab",
                "max_repair_rounds": 1,
                "seed_files": {"broken.py": "def oops(:\n    pass\n"},
            },
        },
    ).json()["output"]
    mid = m["mission_id"]

    # Pause -> Resume asynchronously in background -> polls to COMPLETED with repair round recorded!
    paused = client.post("/operations/execute", json={"operation_name": "harness.pause_mission", "input": {"project_id": 12, "mission_id": mid}}).json()["output"]
    assert paused["status"] == "PAUSED"

    resumed = client.post(
        "/operations/execute",
        json={"operation_name": "harness.resume_mission", "input": {"project_id": 12, "mission_id": mid, "background": True}},
    )
    assert resumed.status_code == 200
    for _ in range(30):
        cur = client.post("/operations/execute", json={"operation_name": "harness.inspect_mission", "input": {"project_id": 12, "mission_id": mid}}).json()["output"]
        if cur["status"] == "COMPLETED":
            break
        time.sleep(0.05)
    assert cur["status"] == "COMPLETED"
    patch = client.post("/operations/execute", json={"operation_name": "harness.mission_export_patch", "input": {"project_id": 12, "mission_id": mid}}).json()["output"]
    assert any(cs["agent_role"] == "autonomous-repair" for cs in patch["changesets"])
