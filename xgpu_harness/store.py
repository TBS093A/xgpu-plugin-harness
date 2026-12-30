"""Versioned durable SQLite store for xgpu-harness (Missions, Knowledge Bases, LLM FinOps ledger)."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

_MIGRATION_V1 = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS knowledge_bases (
    kb_id TEXT PRIMARY KEY,
    project_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    chunk_size INTEGER NOT NULL DEFAULT 600,
    chunk_overlap INTEGER NOT NULL DEFAULT 80,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_kb_project ON knowledge_bases(project_id);

CREATE TABLE IF NOT EXISTS kb_chunks (
    chunk_id TEXT PRIMARY KEY,
    kb_id TEXT NOT NULL,
    project_id INTEGER NOT NULL,
    doc_id TEXT NOT NULL,
    title TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (kb_id) REFERENCES knowledge_bases(kb_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_chunks_project_kb ON kb_chunks(project_id, kb_id);

CREATE TABLE IF NOT EXISTS missions (
    mission_id TEXT PRIMARY KEY,
    project_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    objective TEXT NOT NULL,
    model TEXT NOT NULL,
    target_site TEXT NOT NULL,
    target_kind TEXT NOT NULL DEFAULT 'vm',
    kb_id TEXT,
    status TEXT NOT NULL,
    max_cost_usd REAL NOT NULL DEFAULT 5.0,
    max_parallel_agents INTEGER NOT NULL DEFAULT 4,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    tokens_used INTEGER NOT NULL DEFAULT 0,
    assigned_hosts_json TEXT NOT NULL DEFAULT '[]',
    final_summary TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_missions_project ON missions(project_id);

CREATE TABLE IF NOT EXISTS mission_tasks (
    task_id TEXT PRIMARY KEY,
    mission_id TEXT NOT NULL,
    project_id INTEGER NOT NULL,
    seq INTEGER NOT NULL,
    role TEXT NOT NULL,
    prompt TEXT NOT NULL,
    assigned_host TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    output_text TEXT NOT NULL DEFAULT '',
    rag_sources_json TEXT NOT NULL DEFAULT '[]',
    tokens_used INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    latency_ms REAL NOT NULL DEFAULT 0.0,
    cache_hit INTEGER NOT NULL DEFAULT 0,
    error TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    FOREIGN KEY (mission_id) REFERENCES missions(mission_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_mtasks_mission ON mission_tasks(mission_id, seq);

CREATE TABLE IF NOT EXISTS llm_usage_ledger (
    entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL,
    consumer TEXT NOT NULL,
    ref_id TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL,
    provider TEXT NOT NULL DEFAULT 'xgpu-core',
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    saved_cost_usd REAL NOT NULL DEFAULT 0.0,
    latency_ms REAL NOT NULL DEFAULT 0.0,
    cache_hit INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ledger_project ON llm_usage_ledger(project_id);

CREATE TABLE IF NOT EXISTS mission_archives (
    mission_id TEXT PRIMARY KEY,
    project_id INTEGER NOT NULL,
    branch TEXT NOT NULL,
    unified_diff TEXT NOT NULL DEFAULT '',
    changesets_json TEXT NOT NULL DEFAULT '[]',
    agent_memory_json TEXT NOT NULL DEFAULT '{}',
    archived_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_archives_project ON mission_archives(project_id);
"""


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


class HarnessStore:
    """Thread-safe versioned SQLite persistence for Harness state (':memory:' or file path)."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
        self._migrate()

    def _migrate(self) -> None:
        with self._lock:
            self._conn.executescript(_MIGRATION_V1)
            row = self._conn.execute("SELECT value FROM schema_meta WHERE key = 'schema_version'").fetchone()
            if row is None:
                self._conn.execute(
                    "INSERT INTO schema_meta (key, value) VALUES ('schema_version', ?)",
                    (str(SCHEMA_VERSION),),
                )
            else:
                existing = int(row["value"])
                if existing > SCHEMA_VERSION:
                    raise RuntimeError(
                        f"Harness store schema v{existing} is newer than supported v{SCHEMA_VERSION}"
                    )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # --- Knowledge Bases -----------------------------------------------------------------------

    def create_kb(
        self,
        *,
        kb_id: str,
        project_id: int,
        name: str,
        description: str,
        chunk_size: int,
        chunk_overlap: int,
    ) -> dict[str, Any]:
        now = _now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO knowledge_bases (kb_id, project_id, name, description, chunk_size, chunk_overlap, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (kb_id, project_id, name, description, chunk_size, chunk_overlap, now),
            )
            self._conn.commit()
        return self.get_kb(kb_id=kb_id, project_id=project_id)

    def get_kb(self, *, kb_id: str, project_id: int) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT kb.*, COUNT(c.chunk_id) AS chunk_count, COUNT(DISTINCT c.doc_id) AS doc_count
                FROM knowledge_bases kb
                LEFT JOIN kb_chunks c ON c.kb_id = kb.kb_id
                WHERE kb.kb_id = ? AND kb.project_id = ?
                GROUP BY kb.kb_id
                """,
                (kb_id, project_id),
            ).fetchone()
        if row is None:
            raise KeyError(f"Knowledge base {kb_id!r} not found in project {project_id}")
        return dict(row)

    def list_kbs(self, *, project_id: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT kb.*, COUNT(c.chunk_id) AS chunk_count, COUNT(DISTINCT c.doc_id) AS doc_count
                FROM knowledge_bases kb
                LEFT JOIN kb_chunks c ON c.kb_id = kb.kb_id
                WHERE kb.project_id = ?
                GROUP BY kb.kb_id
                ORDER BY kb.created_at DESC
                """,
                (project_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def replace_doc_chunks(
        self,
        *,
        kb_id: str,
        project_id: int,
        doc_id: str,
        title: str,
        chunks: list[tuple[str, int, str, dict[str, Any]]],
    ) -> int:
        now = _now_iso()
        with self._lock:
            self._conn.execute(
                "DELETE FROM kb_chunks WHERE kb_id = ? AND project_id = ? AND doc_id = ?",
                (kb_id, project_id, doc_id),
            )
            self._conn.executemany(
                """
                INSERT INTO kb_chunks (chunk_id, kb_id, project_id, doc_id, title, chunk_index, content, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (cid, kb_id, project_id, doc_id, title, idx, text, json.dumps(meta, sort_keys=True), now)
                    for cid, idx, text, meta in chunks
                ],
            )
            self._conn.commit()
        return len(chunks)

    def fetch_chunks(self, *, project_id: int, kb_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if kb_id:
                rows = self._conn.execute(
                    "SELECT * FROM kb_chunks WHERE project_id = ? AND kb_id = ? ORDER BY doc_id, chunk_index",
                    (project_id, kb_id),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM kb_chunks WHERE project_id = ? ORDER BY kb_id, doc_id, chunk_index",
                    (project_id,),
                ).fetchall()
        return [dict(r) for r in rows]

    # --- Missions & Swarm Tasks ----------------------------------------------------------------

    def save_mission(self, mission: dict[str, Any], tasks: list[dict[str, Any]]) -> None:
        now = _now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO missions (
                    mission_id, project_id, title, objective, model, target_site, target_kind,
                    kb_id, status, max_cost_usd, max_parallel_agents, cost_usd, tokens_used,
                    assigned_hosts_json, final_summary, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(mission_id) DO UPDATE SET
                    status = excluded.status,
                    cost_usd = excluded.cost_usd,
                    tokens_used = excluded.tokens_used,
                    assigned_hosts_json = excluded.assigned_hosts_json,
                    final_summary = excluded.final_summary,
                    updated_at = excluded.updated_at
                """,
                (
                    mission["mission_id"],
                    mission["project_id"],
                    mission["title"],
                    mission["objective"],
                    mission["model"],
                    mission["target_site"],
                    mission.get("target_kind", "vm"),
                    mission.get("kb_id"),
                    mission["status"],
                    mission["max_cost_usd"],
                    mission["max_parallel_agents"],
                    mission.get("cost_usd", 0.0),
                    mission.get("tokens_used", 0),
                    json.dumps(mission.get("assigned_hosts") or []),
                    mission.get("final_summary", ""),
                    mission.get("created_at") or now,
                    now,
                ),
            )
            for t in tasks:
                self._conn.execute(
                    """
                    INSERT INTO mission_tasks (
                        task_id, mission_id, project_id, seq, role, prompt, assigned_host,
                        status, output_text, rag_sources_json, tokens_used, cost_usd,
                        latency_ms, cache_hit, error, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(task_id) DO UPDATE SET
                        assigned_host = excluded.assigned_host,
                        status = excluded.status,
                        output_text = excluded.output_text,
                        rag_sources_json = excluded.rag_sources_json,
                        tokens_used = excluded.tokens_used,
                        cost_usd = excluded.cost_usd,
                        latency_ms = excluded.latency_ms,
                        cache_hit = excluded.cache_hit,
                        error = excluded.error,
                        updated_at = excluded.updated_at
                    """,
                    (
                        t["task_id"],
                        mission["mission_id"],
                        mission["project_id"],
                        t["seq"],
                        t["role"],
                        t["prompt"],
                        t.get("assigned_host", ""),
                        t["status"],
                        t.get("output_text", ""),
                        json.dumps(t.get("rag_sources") or []),
                        t.get("tokens_used", 0),
                        t.get("cost_usd", 0.0),
                        t.get("latency_ms", 0.0),
                        1 if t.get("cache_hit") else 0,
                        t.get("error", ""),
                        now,
                    ),
                )
            self._conn.commit()

    def get_mission(self, *, mission_id: str, project_id: int) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM missions WHERE mission_id = ? AND project_id = ?",
                (mission_id, project_id),
            ).fetchone()
            if row is None:
                raise KeyError(f"Mission {mission_id!r} not found in project {project_id}")
            task_rows = self._conn.execute(
                "SELECT * FROM mission_tasks WHERE mission_id = ? ORDER BY seq ASC",
                (mission_id,),
            ).fetchall()
        out = dict(row)
        out["assigned_hosts"] = json.loads(out.pop("assigned_hosts_json") or "[]")
        out["tasks"] = [
            {
                **{k: v for k, v in dict(tr).items() if k != "rag_sources_json"},
                "cache_hit": bool(tr["cache_hit"]),
                "rag_sources": json.loads(tr["rag_sources_json"] or "[]"),
            }
            for tr in task_rows
        ]
        out["tasks_total"] = len(out["tasks"])
        out["tasks_completed"] = sum(1 for t in out["tasks"] if t["status"] == "COMPLETED")
        return out

    def list_missions(self, *, project_id: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT m.*,
                       COUNT(t.task_id) AS tasks_total,
                       SUM(CASE WHEN t.status = 'COMPLETED' THEN 1 ELSE 0 END) AS tasks_completed
                FROM missions m
                LEFT JOIN mission_tasks t ON t.mission_id = m.mission_id
                WHERE m.project_id = ?
                GROUP BY m.mission_id
                ORDER BY m.created_at DESC
                """,
                (project_id,),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["assigned_hosts"] = json.loads(item.pop("assigned_hosts_json") or "[]")
            item["tasks_completed"] = int(item.get("tasks_completed") or 0)
            result.append(item)
        return result

    def claim_mission_for_dispatch(self, *, mission_id: str, project_id: int) -> bool:
        """Atomically transition PLANNED/PAUSED -> RUNNING so at most one executor claims a mission."""
        now = _now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE missions
                SET status = 'RUNNING', updated_at = ?
                WHERE mission_id = ? AND project_id = ? AND status IN ('PLANNED', 'PAUSED')
                """,
                (now, mission_id, project_id),
            )
            self._conn.commit()
            return cur.rowcount == 1

    def approve_mission_plan(self, *, mission_id: str, project_id: int) -> bool:
        """Atomically transition AWAITING_APPROVAL -> PLANNED after operator review."""
        now = _now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE missions
                SET status = 'PLANNED', updated_at = ?
                WHERE mission_id = ? AND project_id = ? AND status = 'AWAITING_APPROVAL'
                """,
                (now, mission_id, project_id),
            )
            self._conn.commit()
            return cur.rowcount == 1

    def save_mission_archive(
        self,
        *,
        mission_id: str,
        project_id: int,
        branch: str,
        unified_diff: str,
        changesets: list[dict[str, Any]],
        agent_memory: dict[str, Any],
    ) -> dict[str, Any]:
        now = _now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO mission_archives (
                    mission_id, project_id, branch, unified_diff, changesets_json, agent_memory_json, archived_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(mission_id) DO UPDATE SET
                    unified_diff = excluded.unified_diff,
                    changesets_json = excluded.changesets_json,
                    agent_memory_json = excluded.agent_memory_json,
                    archived_at = excluded.archived_at
                """,
                (
                    mission_id,
                    project_id,
                    branch,
                    unified_diff,
                    json.dumps(changesets),
                    json.dumps(agent_memory),
                    now,
                ),
            )
            self._conn.commit()
        return {
            "mission_id": mission_id,
            "project_id": project_id,
            "branch": branch,
            "unified_diff": unified_diff,
            "changesets": changesets,
            "agent_memory": agent_memory,
            "archived_at": now,
        }

    def get_mission_archive(self, *, mission_id: str, project_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM mission_archives WHERE mission_id = ? AND project_id = ?",
                (mission_id, project_id),
            ).fetchone()
        if row is None:
            return None
        return {
            "mission_id": row["mission_id"],
            "project_id": row["project_id"],
            "branch": row["branch"],
            "unified_diff": row["unified_diff"],
            "changesets": json.loads(row["changesets_json"] or "[]"),
            "agent_memory": json.loads(row["agent_memory_json"] or "{}"),
            "archived_at": row["archived_at"],
        }

    # --- LLM Hosting FinOps Ledger -------------------------------------------------------------

    def record_llm_usage(
        self,
        *,
        project_id: int,
        consumer: str,
        ref_id: str,
        model: str,
        provider: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
        saved_cost_usd: float,
        latency_ms: float,
        cache_hit: bool,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO llm_usage_ledger (
                    project_id, consumer, ref_id, model, provider,
                    prompt_tokens, completion_tokens, cost_usd, saved_cost_usd,
                    latency_ms, cache_hit, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    consumer,
                    ref_id,
                    model,
                    provider,
                    prompt_tokens,
                    completion_tokens,
                    cost_usd,
                    saved_cost_usd,
                    latency_ms,
                    1 if cache_hit else 0,
                    _now_iso(),
                ),
            )
            self._conn.commit()

    def finops_summary(self, *, project_id: int) -> dict[str, Any]:
        with self._lock:
            totals = self._conn.execute(
                """
                SELECT COUNT(*) AS requests,
                       COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                       COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                       COALESCE(SUM(cost_usd), 0.0) AS total_cost_usd,
                       COALESCE(SUM(saved_cost_usd), 0.0) AS cache_savings_usd,
                       COALESCE(SUM(cache_hit), 0) AS cache_hits,
                       COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms
                FROM llm_usage_ledger
                WHERE project_id = ?
                """,
                (project_id,),
            ).fetchone()
            by_model = self._conn.execute(
                """
                SELECT model,
                       COUNT(*) AS requests,
                       COALESCE(SUM(prompt_tokens + completion_tokens), 0) AS total_tokens,
                       COALESCE(SUM(cost_usd), 0.0) AS cost_usd,
                       COALESCE(SUM(saved_cost_usd), 0.0) AS cache_savings_usd
                FROM llm_usage_ledger
                WHERE project_id = ?
                GROUP BY model
                ORDER BY cost_usd DESC, requests DESC
                """,
                (project_id,),
            ).fetchall()
            by_consumer = self._conn.execute(
                """
                SELECT consumer,
                       COUNT(*) AS requests,
                       COALESCE(SUM(prompt_tokens + completion_tokens), 0) AS total_tokens,
                       COALESCE(SUM(cost_usd), 0.0) AS cost_usd
                FROM llm_usage_ledger
                WHERE project_id = ?
                GROUP BY consumer
                ORDER BY cost_usd DESC, requests DESC
                """,
                (project_id,),
            ).fetchall()

        req_count = int(totals["requests"] or 0)
        cache_hits = int(totals["cache_hits"] or 0)
        total_tokens = int(totals["prompt_tokens"] or 0) + int(totals["completion_tokens"] or 0)
        total_cost = round(float(totals["total_cost_usd"] or 0.0), 6)
        cache_savings = round(float(totals["cache_savings_usd"] or 0.0), 6)
        return {
            "project_id": project_id,
            "total_requests": req_count,
            "cache_hits": cache_hits,
            "cache_hit_rate_pct": round((cache_hits / req_count) * 100.0, 2) if req_count else 0.0,
            "prompt_tokens": int(totals["prompt_tokens"] or 0),
            "completion_tokens": int(totals["completion_tokens"] or 0),
            "total_tokens": total_tokens,
            "total_cost_usd": total_cost,
            "cache_savings_usd": cache_savings,
            "avg_latency_ms": round(float(totals["avg_latency_ms"] or 0.0), 2),
            "by_model": [dict(r) for r in by_model],
            "by_consumer": [dict(r) for r in by_consumer],
        }
