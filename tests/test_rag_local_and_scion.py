"""Tests for rag.local FTS5 adapter, Scion v0.3 RuntimeEnginePort adapter & Core PLG03 infra proxy."""

from __future__ import annotations

import json
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from xgpu_harness.adapters import HttpInfraEnvironmentProvider
from xgpu_harness.app import create_app
from xgpu_harness.rag import KnowledgeBaseService
from xgpu_harness.rag_local import RagLocalSqliteAdapter
from xgpu_harness.scion_engine import ScionRuntimeEngineAdapter
from xgpu_harness.store import HarnessStore


def _build_rag_local_fixture(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE chunks (
            id INTEGER PRIMARY KEY,
            project TEXT, path TEXT, start_line INTEGER, end_line INTEGER, symbol TEXT,
            content TEXT, terms TEXT
        );
        CREATE VIRTUAL TABLE chunks_fts USING fts5 (
            content, path, symbol, terms,
            content='chunks', content_rowid='id', tokenize='unicode61 remove_diacritics 2'
        );
        INSERT INTO chunks (id, project, path, start_line, end_line, symbol, content, terms)
        VALUES (
            1, 'xgpu-backend', 'application_v2/xgpu/endpoints/optimizer.py', 10, 45, 'build_optimization_plan',
            'Selects llama-cpp CUDA runtime and heterogeneous pipeline parallelism weights across GPU hosts.',
            'llama cpp cuda pipeline parallelism optimizer'
        );
        INSERT INTO chunks_fts (rowid, content, path, symbol, terms)
        SELECT id, content, path, symbol, terms FROM chunks;
        """
    )
    conn.commit()
    conn.close()


def test_rag_local_sqlite_adapter_and_kb_query_integration(tmp_path: Path):
    rag_db = tmp_path / "rag_local.db"
    _build_rag_local_fixture(rag_db)
    adapter = RagLocalSqliteAdapter(rag_db)
    assert adapter.available()

    store = HarnessStore(":memory:")
    kb = KnowledgeBaseService(store, rag_local=adapter)
    res = kb.query(project_id=1, kb_id="rag.local", query="pipeline parallelism optimizer", top_k=3)
    assert len(res["hits"]) == 1
    hit = res["hits"][0]
    assert hit["kb_id"] == "rag.local"
    assert "build_optimization_plan" in hit["title"]
    assert hit["metadata"]["project"] == "xgpu-backend"

    # Default kb_id=None merges rag.local hits automatically
    merged = kb.query(project_id=1, query="llama-cpp CUDA", top_k=3)
    assert len(merged["hits"]) == 1

    # Virtual kb_id="rag.local" is accepted in Mission creation without requiring a DB row
    from xgpu_harness.missions import MissionSwarmOrchestrator
    from xgpu_harness.ports import InMemoryInfraProvider
    from xgpu_harness.router import GovernedLlmRouter

    infra = InMemoryInfraProvider()
    infra.register_target(project_id=1, site="lab", target_kind="vm")
    orch = MissionSwarmOrchestrator(store=store, infra=infra, router=GovernedLlmRouter(store=store), rag=kb)
    msn = orch.create_mission(
        project_id=1,
        title="Code Audit",
        objective="Check optimizer",
        model="qwen2.5-1.5b-gguf",
        target_site="lab",
        kb_id="rag.local",
    )
    assert msn["kb_id"] == "rag.local"
    store.close()


def test_scion_engine_adapter_http_control_and_core_plg03_proxy():
    seen: list[tuple[str, str]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def do_GET(self) -> None:
            seen.append(("GET", self.path))
            raw = json.dumps({"repo": "xgpu-backend", "current": "msn-1", "control": "idle"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            seen.append(("POST", self.path))
            if self.path == "/control":
                assert self.headers.get("X-Scion") == "control"
                payload = {"ok": True, "action": body.get("action")}
            elif self.path == "/plugins/xgpu-infra/capabilities/infra.inventory.read":
                assert body.get("caller_plugin_id") == "xgpu-harness"
                payload = {"output": {"machines": [{"name": "void-gpu-01", "site": "void-lab", "consumer": "harness", "online": True}]}}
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
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        # 1. Scion engine registered in catalog and talks to HTTP /state & /control
        scion = ScionRuntimeEngineAdapter(scion_url=url)
        assert scion.health()["healthy"] is True
        started = scion.start(deployment_id="dep-scion-1", config={"goal": "Refactor scheduler"})
        assert started["state"] == "RUNNING"
        assert scion.pause(deployment_id="dep-scion-1")["state"] == "PAUSED"
        assert scion.status(deployment_id="dep-scion-1")["scion"]["repo"] == "xgpu-backend"
        assert scion.stop(deployment_id="dep-scion-1")["state"] == "STOPPED"
        assert len(scion.events(deployment_id="dep-scion-1")) == 3

        # 2. Default app exposes scion-v03 in /health & harness.list_engines
        client = TestClient(create_app(_defer_startup_check=True))
        assert "scion-v03" in client.get("/health").json()["engines"]

        # 3. Core PLG03 proxy for HttpInfraEnvironmentProvider
        infra = HttpInfraEnvironmentProvider(core_url=url, core_token="pat-core")
        verified = infra.verify_target(project_id=1, site="void-lab", target_kind="vm")
        assert verified["hosts"] == ["void-gpu-01"]
    finally:
        srv.shutdown()
        srv.server_close()
