"""Distributed Multi-Agent Mission / Swarm Orchestrator on xgpu-infra hosts powered by Core Registry LLMs."""

from __future__ import annotations

import uuid
from typing import Any

from xgpu_harness.ports import InfraEnvironmentProvider
from xgpu_harness.rag import KnowledgeBaseService
from xgpu_harness.router import GovernedLlmRouter
from xgpu_harness.store import HarnessStore


def _default_subtasks(objective: str) -> list[dict[str, str]]:
    return [
        {"role": "architect", "prompt": f"Decompose and design execution plan for: {objective}"},
        {"role": "implementer", "prompt": f"Produce primary deliverable and technical steps for: {objective}"},
        {"role": "verifier", "prompt": f"Audit edge cases, risks, and verification criteria for: {objective}"},
    ]


class MissionSwarmOrchestrator:
    """Dispatches huge objectives as parallel multi-agent swarms onto xgpu-infra `consumer=harness` hosts.

    Each worker agent is powered by a Core Model Registry LLM (via GovernedLlmRouter), optionally
    grounded with project Knowledge Bases (via KnowledgeBaseService), and bounded by cost budgets.
    """

    def __init__(
        self,
        *,
        store: HarnessStore,
        infra: InfraEnvironmentProvider,
        router: GovernedLlmRouter,
        rag: KnowledgeBaseService,
    ) -> None:
        self.store = store
        self.infra = infra
        self.router = router
        self.rag = rag

    def create_mission(
        self,
        *,
        project_id: int,
        title: str,
        objective: str,
        model: str,
        target_site: str,
        target_kind: str = "vm",
        kb_id: str | None = None,
        tasks: list[dict[str, Any]] | None = None,
        max_cost_usd: float = 5.0,
        max_parallel_agents: int = 4,
    ) -> dict[str, Any]:
        if not title.strip() or not objective.strip():
            raise ValueError("Mission title and objective are required")
        if not model.strip():
            raise ValueError("Core Model Registry model identifier is required")
        if kb_id and kb_id != "rag.local":
            self.store.get_kb(kb_id=kb_id, project_id=project_id)

        mission_id = f"msn-{uuid.uuid4().hex[:10]}"
        raw_tasks = tasks if tasks else _default_subtasks(objective.strip())
        task_rows = [
            {
                "task_id": f"{mission_id}-t{idx + 1}",
                "seq": idx + 1,
                "role": str(item.get("role") or f"agent-{idx + 1}"),
                "prompt": str(item.get("prompt") or "").strip(),
                "status": "QUEUED",
            }
            for idx, item in enumerate(raw_tasks)
            if str(item.get("prompt") or "").strip()
        ]
        if not task_rows:
            raise ValueError("Mission must contain at least one non-empty sub-task")

        mission = {
            "mission_id": mission_id,
            "project_id": project_id,
            "title": title.strip(),
            "objective": objective.strip(),
            "model": model.strip(),
            "target_site": target_site.strip(),
            "target_kind": target_kind.strip() or "vm",
            "kb_id": kb_id or None,
            "status": "PLANNED",
            "max_cost_usd": float(max_cost_usd),
            "max_parallel_agents": max(1, int(max_parallel_agents)),
            "cost_usd": 0.0,
            "tokens_used": 0,
            "assigned_hosts": [],
            "final_summary": "",
        }
        self.store.save_mission(mission, task_rows)
        return self.store.get_mission(mission_id=mission_id, project_id=project_id)

    def dispatch_mission(self, *, project_id: int, mission_id: str) -> dict[str, Any]:
        mission = self.store.get_mission(mission_id=mission_id, project_id=project_id)
        if mission["status"] == "CANCELLED":
            raise ValueError(f"Mission {mission_id!r} was cancelled and cannot be dispatched")

        # Verify consumer=harness infrastructure via xgpu-infra contract (never DB/tfstate)
        target = self.infra.verify_target(
            project_id=project_id,
            site=mission["target_site"],
            target_kind=mission["target_kind"],
        )
        hosts = list(target.get("hosts") or [f"{mission['target_site']}-worker-1"])
        mission["assigned_hosts"] = hosts[: mission["max_parallel_agents"]]
        mission["status"] = "RUNNING"

        total_cost = float(mission.get("cost_usd") or 0.0)
        total_tokens = int(mission.get("tokens_used") or 0)
        tasks = list(mission["tasks"])

        for idx, task in enumerate(tasks):
            if task["status"] == "COMPLETED":
                continue
            if total_cost >= float(mission["max_cost_usd"]):
                task["status"] = "BUDGET_EXCEEDED"
                task["error"] = f"Mission budget ${mission['max_cost_usd']:.2f} exhausted"
                mission["status"] = "BUDGET_EXCEEDED"
                continue

            host = mission["assigned_hosts"][idx % len(mission["assigned_hosts"])]
            task["assigned_host"] = host

            rag_hits: list[dict[str, Any]] = []
            rag_block = ""
            if mission.get("kb_id"):
                q = self.rag.query(project_id=project_id, query=task["prompt"], kb_id=mission["kb_id"], top_k=3)
                rag_hits = q["hits"]
                if rag_hits:
                    rag_block = "\n\nKnowledge Base context:\n" + "\n".join(
                        f"- [{h['title']}] {h['text'][:300]}" for h in rag_hits
                    )

            messages = [
                {
                    "role": "system",
                    "content": (
                        f"You are agent role '{task['role']}' running on host '{host}' "
                        f"for mission '{mission['title']}'."
                    ),
                },
                {"role": "user", "content": f"{task['prompt']}{rag_block}"},
            ]
            res = self.router.route(
                project_id=project_id,
                model=mission["model"],
                messages=messages,
                consumer=f"mission:{mission_id}",
                ref_id=task["task_id"],
            )
            task["status"] = "COMPLETED"
            task["output_text"] = res["content"]
            task["rag_sources"] = [
                {"kb_id": h["kb_id"], "doc_id": h["doc_id"], "title": h["title"], "score": h["score"]}
                for h in rag_hits
            ]
            task["tokens_used"] = int(res["total_tokens"])
            task["cost_usd"] = float(res["cost_usd"])
            task["latency_ms"] = float(res["latency_ms"])
            task["cache_hit"] = bool(res["cache_hit"])
            total_cost = round(total_cost + task["cost_usd"], 6)
            total_tokens += task["tokens_used"]

        if mission["status"] != "BUDGET_EXCEEDED":
            summary_parts = [f"[{t['role']} @ {t['assigned_host']}]: {t['output_text'][:180]}" for t in tasks]
            mission["final_summary"] = "\n".join(summary_parts)
            mission["status"] = "COMPLETED"

        mission["cost_usd"] = total_cost
        mission["tokens_used"] = total_tokens
        self.store.save_mission(mission, tasks)
        return self.store.get_mission(mission_id=mission_id, project_id=project_id)

    def cancel_mission(self, *, project_id: int, mission_id: str) -> dict[str, Any]:
        mission = self.store.get_mission(mission_id=mission_id, project_id=project_id)
        mission["status"] = "CANCELLED"
        tasks = list(mission["tasks"])
        for t in tasks:
            if t["status"] in ("QUEUED", "RUNNING"):
                t["status"] = "CANCELLED"
        self.store.save_mission(mission, tasks)
        return self.store.get_mission(mission_id=mission_id, project_id=project_id)

    def list_missions(self, *, project_id: int) -> list[dict[str, Any]]:
        return self.store.list_missions(project_id=project_id)

    def inspect_mission(self, *, project_id: int, mission_id: str) -> dict[str, Any]:
        return self.store.get_mission(mission_id=mission_id, project_id=project_id)
