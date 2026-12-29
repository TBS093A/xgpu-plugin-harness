"""End-to-end tests for Harness Multi-Agent Missions, Built-in RAG (PLG03), Governed LLM Router & FinOps."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from xgpu_harness.adapters import HttpCoreLlmAdapter, HttpInfraEnvironmentProvider
from xgpu_harness.app import build_default_service, create_app
from xgpu_harness.ports import InMemoryInfraProvider
from xgpu_harness.store import HarnessStore


def _make_stub_servers() -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            if self.path == "/capabilities/infra.inventory.read":
                payload = {
                    "machines": [
                        {"id": "m-1", "hostname": "harness-gpu-01", "site": "lab-east", "consumer": "harness", "status": "ONLINE"},
                        {"id": "m-2", "hostname": "harness-gpu-02", "site": "lab-east", "consumer": "harness", "status": "ONLINE"},
                        {"id": "m-3", "hostname": "artex-box-01", "site": "lab-east", "consumer": "artex", "status": "ONLINE"},
                    ]
                }
            elif self.path == "/v1/chat/completions":
                payload = {
                    "model": body.get("model", "qwen2.5-1.5b-gguf"),
                    "choices": [{"message": {"role": "assistant", "content": f"Core LLM answer for {body['model']}"}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 80},
                }
            else:
                self.send_response(404)
                self.end_headers()
                return
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_rag_knowledge_base_isolation_and_plg03_capability(tmp_path: Path):
    db_file = tmp_path / "harness.sqlite"
    store = HarnessStore(db_file)
    app = create_app(store=store, _defer_startup_check=True)
    client = TestClient(app)

    # Create KB & ingest runbook in project 10
    r = client.post(
        "/operations/execute",
        json={"operation_name": "harness.kb_create", "input": {"project_id": 10, "name": "Ops Playbooks", "kb_id": "kb-ops"}},
    )
    assert r.status_code == 200, r.text

    r = client.post(
        "/operations/execute",
        json={
            "operation_name": "harness.kb_ingest",
            "input": {
                "project_id": 10,
                "kb_id": "kb-ops",
                "title": "CUDA OOM Recovery",
                "content": "When llama-cpp hits CUDA out of memory, enable q8_0 KV cache quantization and pipeline parallelism across heterogeneous hosts.",
            },
        },
    )
    assert r.status_code == 200, r.text
    assert r.json()["output"]["chunks_indexed"] >= 1

    # Query via PLG03 capability (used by xgpu-plugin-artex!)
    cap = client.post(
        "/capabilities/harness.rag.query",
        json={"project_id": 10, "kb_id": "kb-ops", "query": "CUDA out of memory KV cache", "top_k": 3},
    )
    assert cap.status_code == 200, cap.text
    hits = cap.json()["hits"]
    assert len(hits) == 1
    assert "KV cache quantization" in hits[0]["text"]

    # Cross-project isolation: project 99 cannot see project 10's KB
    isolated = client.post(
        "/capabilities/harness.rag.query",
        json={"project_id": 99, "kb_id": "kb-ops", "query": "CUDA"},
    )
    assert isolated.status_code == 404

    # Persistence check across reopen
    store.close()
    reopened = HarnessStore(db_file)
    assert len(reopened.list_kbs(project_id=10)) == 1
    reopened.close()


def test_multi_agent_swarm_mission_with_http_infra_core_llm_and_finops():
    stub, url = _make_stub_servers()
    try:
        svc = build_default_service()
        svc.infra = HttpInfraEnvironmentProvider(infra_url=url)
        llm = HttpCoreLlmAdapter(core_url=url, token="pat-test")
        app = create_app(service=svc, llm=llm, _defer_startup_check=True)
        client = TestClient(app)

        # Create KB for RAG grounding
        client.post(
            "/operations/execute",
            json={"operation_name": "harness.kb_create", "input": {"project_id": 7, "name": "Architecture", "kb_id": "kb-arch"}},
        )
        client.post(
            "/operations/execute",
            json={
                "operation_name": "harness.kb_ingest",
                "input": {
                    "project_id": 7,
                    "kb_id": "kb-arch",
                    "title": "Sharding Guide",
                    "content": "Pipeline parallelism distributes layers across heterogeneous RTX A2000 and GTX 960M nodes.",
                },
            },
        )

        # Create & dispatch a multi-agent swarm mission powered by Core Registry LLM on xgpu-infra lab-east hosts
        created = client.post(
            "/operations/execute",
            json={
                "operation_name": "harness.create_mission",
                "input": {
                    "project_id": 7,
                    "title": "Cluster Sharding Audit",
                    "objective": "Design and verify heterogeneous pipeline parallelism",
                    "model": "qwen2.5-1.5b-gguf",
                    "target_site": "lab-east",
                    "kb_id": "kb-arch",
                    "max_parallel_agents": 2,
                },
            },
        )
        assert created.status_code == 200, created.text
        mission_id = created.json()["output"]["mission_id"]

        dispatched = client.post(
            "/operations/execute",
            json={"operation_name": "harness.dispatch_mission", "input": {"project_id": 7, "mission_id": mission_id}},
        )
        assert dispatched.status_code == 200, dispatched.text
        out = dispatched.json()["output"]
        assert out["status"] == "COMPLETED"
        assert out["assigned_hosts"] == ["harness-gpu-01", "harness-gpu-02"]
        assert out["tasks_completed"] == 3
        assert all("Core LLM answer" in t["output_text"] for t in out["tasks"])
        assert any(t["rag_sources"] for t in out["tasks"])

        # Route same LLM prompt twice via PLG03 capability -> second call hits HAR04 cache & records FinOps savings
        cap1 = client.post(
            "/capabilities/harness.llm.route",
            json={
                "project_id": 7,
                "model": "qwen2.5-1.5b-gguf",
                "consumer": "artex",
                "messages": [{"role": "user", "content": "Analyze TLS posture"}],
            },
        )
        cap2 = client.post(
            "/capabilities/harness.llm.route",
            json={
                "project_id": 7,
                "model": "qwen2.5-1.5b-gguf",
                "consumer": "artex",
                "messages": [{"role": "user", "content": "Analyze TLS posture"}],
            },
        )
        assert cap1.status_code == 200 and cap1.json()["cache_hit"] is False
        assert cap2.status_code == 200 and cap2.json()["cache_hit"] is True
        assert cap2.json()["saved_cost_usd"] > 0

        # FinOps summary aggregates both harness mission and artex consumer + cache savings
        finops = client.post(
            "/operations/execute",
            json={"operation_name": "harness.finops_summary", "input": {"project_id": 7}},
        )
        assert finops.status_code == 200
        f = finops.json()["output"]
        assert f["total_requests"] == 5
        assert f["cache_hits"] == 1
        assert f["cache_savings_usd"] > 0
        consumers = {row["consumer"] for row in f["by_consumer"]}
        assert "artex" in consumers
        assert f"mission:{mission_id}" in consumers

        # Define bot & list/cancel mission operations
        bot = client.post(
            "/operations/execute",
            json={
                "operation_name": "harness.define_bot",
                "input": {"bot_id": "bot-1", "project_id": 7, "name": "Ops Bot", "model": "qwen2.5-1.5b-gguf"},
            },
        )
        assert bot.status_code == 200
        assert client.post("/operations/execute", json={"operation_name": "harness.list_missions", "input": {"project_id": 7}}).status_code == 200
        assert client.post("/operations/execute", json={"operation_name": "harness.cancel_mission", "input": {"project_id": 7, "mission_id": mission_id}}).json()["output"]["status"] == "CANCELLED"
    finally:
        stub.shutdown()
        stub.server_close()


def test_mission_budget_enforcement_halts_remaining_tasks():
    svc = build_default_service()
    assert isinstance(svc.infra, InMemoryInfraProvider)
    svc.infra.register_target(project_id=3, site="local-lab", target_kind="vm")
    client = TestClient(create_app(service=svc, _defer_startup_check=True))

    created = client.post(
        "/operations/execute",
        json={
            "operation_name": "harness.create_mission",
            "input": {
                "project_id": 3,
                "title": "Zero Budget Test",
                "objective": "Run tasks under strict cap",
                "model": "qwen-0.5b",
                "target_site": "local-lab",
                "max_cost_usd": 0.0,
            },
        },
    )
    mid = created.json()["output"]["mission_id"]
    res = client.post("/operations/execute", json={"operation_name": "harness.dispatch_mission", "input": {"project_id": 3, "mission_id": mid}})
    assert res.status_code == 200
    assert res.json()["output"]["status"] == "BUDGET_EXCEEDED"
    assert all(t["status"] == "BUDGET_EXCEEDED" for t in res.json()["output"]["tasks"])
