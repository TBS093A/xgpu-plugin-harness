"""Regression test for P0 double-dispatch concurrency bug in xgpu-plugin-harness.

Invariant:
Two concurrent `harness.dispatch_mission` API calls for the same mission MUST result in:
- Atomic claim by at most ONE executor (no duplicate worker threads),
- Exactly ONE LLM provider invocation for a 1-step mission,
- Exactly ONE FinOps ledger cost entry.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from xgpu_harness.adapters import LlmCompletionResult
from xgpu_harness.app import build_default_service, create_app
from xgpu_harness.ports import InMemoryInfraProvider
from xgpu_harness.sandbox import MissionWorkspaceManager


class _BarrierLlm:
    """Stub LLM that pauses the first call on a barrier so a concurrent dispatch arrives mid-flight."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self.first_entered = threading.Event()
        self.release_first = threading.Event()

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> dict[str, Any]:
        with self._lock:
            call_num = len(self.calls) + 1
            self.calls.append({"call_num": call_num, "model": model})
        if call_num == 1:
            self.first_entered.set()
            self.release_first.wait(timeout=5.0)
        return LlmCompletionResult(
            model=model,
            provider="barrier-test-llm",
            content=f"Completed step #{call_num}",
            prompt_tokens=20,
            completion_tokens=10,
            latency_ms=12.0,
        )


def test_concurrent_dispatch_mission_claims_atomically_and_bills_once(tmp_path: Path):
    svc = build_default_service()
    assert isinstance(svc.infra, InMemoryInfraProvider)
    svc.infra.register_target(project_id=55, site="void-lab", target_kind="vm")

    barrier_llm = _BarrierLlm()
    app = create_app(service=svc, llm=barrier_llm, _defer_startup_check=True)
    app.state.mission_orchestrator.workspaces = MissionWorkspaceManager(tmp_path / "missions")
    client = TestClient(app)

    created = client.post(
        "/operations/execute",
        json={
            "operation_name": "harness.create_mission",
            "input": {
                "project_id": 55,
                "title": "Single-step atomic mission",
                "objective": "Run one step exactly once even under concurrent dispatch",
                "model": "qwen2.5-1.5b-gguf",
                "target_site": "void-lab",
                "max_repair_rounds": 0,
                "tasks": [{"role": "coder", "prompt": "Perform one atomic step"}],
            },
        },
    )
    assert created.status_code == 200
    mission_id = created.json()["output"]["mission_id"]

    # Fire first dispatch in background thread and wait until it enters the LLM call
    def _call_dispatch(bg: bool) -> dict[str, Any]:
        resp = client.post(
            "/operations/execute",
            json={
                "operation_name": "harness.dispatch_mission",
                "input": {"project_id": 55, "mission_id": mission_id, "background": bg},
            },
        )
        assert resp.status_code == 200, resp.text
        return resp.json()["output"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_call_dispatch, True)
        assert barrier_llm.first_entered.wait(timeout=3.0), "First executor never entered LLM"
        # Second concurrent dispatch arrives while first is actively running inside the LLM
        f2 = pool.submit(_call_dispatch, True)
        out2 = f2.result(timeout=5.0)
        barrier_llm.release_first.set()
        out1 = f1.result(timeout=5.0)

    # Wait for mission completion
    for _ in range(40):
        cur = client.post(
            "/operations/execute",
            json={"operation_name": "harness.inspect_mission", "input": {"project_id": 55, "mission_id": mission_id}},
        ).json()["output"]
        if cur["status"] == "COMPLETED":
            break
        time.sleep(0.05)

    assert cur["status"] == "COMPLETED"
    assert out1["mission_id"] == mission_id
    assert out2["already_running"] is True
    # Strict invariants: exactly 1 LLM call and exactly 1 FinOps ledger entry!
    assert len(barrier_llm.calls) == 1, f"Expected 1 LLM call, got {len(barrier_llm.calls)}"
    finops = client.post(
        "/operations/execute",
        json={"operation_name": "harness.finops_summary", "input": {"project_id": 55}},
    ).json()["output"]
    assert finops["total_requests"] == 1, f"Expected 1 billed request, got {finops['total_requests']}"
