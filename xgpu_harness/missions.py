"""Distributed Multi-Agent Mission / Swarm Orchestrator with Per-Mission RAG, Per-Mission Scion, Repair Loop & Async Execution."""

from __future__ import annotations

import threading
import uuid
from typing import Any

from xgpu_harness.ports import InfraEnvironmentProvider
from xgpu_harness.rag import KnowledgeBaseService
from xgpu_harness.router import GovernedLlmRouter
from xgpu_harness.sandbox import MissionWorkspaceManager
from xgpu_harness.store import HarnessStore


def _default_subtasks(objective: str) -> list[dict[str, str]]:
    return [
        {"role": "architect", "task_class": "reasoning", "prompt": f"Decompose and design execution plan for: {objective}"},
        {"role": "implementer", "task_class": "code", "prompt": f"Produce primary deliverable and technical steps for: {objective}"},
        {"role": "verifier", "task_class": "fast", "prompt": f"Audit edge cases, risks, and verification criteria for: {objective}"},
    ]


class MissionSwarmOrchestrator:
    """Dispatches huge objectives as isolated multi-agent swarms onto xgpu-infra hosts.

    Each mission owns its own private `rag.db` (FTS5 + AST index) and private Scion changeset
    workspace (`MissionWorkspaceManager`), runs Smart Model Tiering via Core Model Registry LLMs,
    supports sync or async background execution with Pause/Resume/Cancel, runs an Autonomous Verify
    & Repair loop, and exports a clean unified patch on archive/teardown.
    """

    def __init__(
        self,
        *,
        store: HarnessStore,
        infra: InfraEnvironmentProvider,
        router: GovernedLlmRouter,
        rag: KnowledgeBaseService,
        workspaces: MissionWorkspaceManager | None = None,
    ) -> None:
        self.store = store
        self.infra = infra
        self.router = router
        self.rag = rag
        self.workspaces = workspaces or MissionWorkspaceManager()
        self._control_lock = threading.RLock()
        self._paused: set[str] = set()
        self._cancelled: set[str] = set()
        self._mission_opts: dict[str, dict[str, Any]] = {}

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
        fast_model: str = "",
        reasoning_model: str = "",
        seed_files: dict[str, str] | None = None,
        max_repair_rounds: int = 1,
        isolated_workspace: bool = True,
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

        # Provision dedicated per-mission RAG + Scion workspace
        workspace_info: dict[str, Any] = {"active": False}
        if isolated_workspace:
            initial_files = dict(seed_files or {})
            if "MISSION_OBJECTIVE.md" not in initial_files:
                initial_files["MISSION_OBJECTIVE.md"] = f"# {title.strip()}\n\n{objective.strip()}\n"
            sandbox = self.workspaces.get(mission_id)
            workspace_info = sandbox.initialize(seed_files=initial_files)

        self._mission_opts[mission_id] = {
            "fast_model": fast_model.strip(),
            "reasoning_model": reasoning_model.strip(),
            "max_repair_rounds": max(0, int(max_repair_rounds)),
            "isolated_workspace": isolated_workspace,
            "task_meta": {
                f"{mission_id}-t{idx + 1}": {
                    "task_class": str(item.get("task_class") or item.get("role") or ""),
                    "file_updates": dict(item.get("file_updates") or {}),
                }
                for idx, item in enumerate(raw_tasks)
            },
        }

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
        out = self.store.get_mission(mission_id=mission_id, project_id=project_id)
        out["workspace"] = workspace_info
        return out

    def _gather_rag_hits(self, *, project_id: int, mission_id: str, kb_id: str | None, query: str) -> list[dict[str, Any]]:
        sandbox = self.workspaces.get(mission_id)
        mission_hits = sandbox.query_rag(query=query, top_k=3) if sandbox.rag_db_path.is_file() else []
        external_hits: list[dict[str, Any]] = []
        if kb_id:
            external_hits = self.rag.query(project_id=project_id, query=query, kb_id=kb_id, top_k=3)["hits"]
        combined = sorted(mission_hits + external_hits, key=lambda h: float(h.get("score") or 0.0), reverse=True)
        return combined[:4]

    def _execute_mission_sync(self, *, project_id: int, mission_id: str, hosts: list[str]) -> dict[str, Any]:
        mission = self.store.get_mission(mission_id=mission_id, project_id=project_id)
        opts = self._mission_opts.get(mission_id, {})
        task_meta = opts.get("task_meta") or {}
        sandbox = self.workspaces.get(mission_id)

        mission["assigned_hosts"] = hosts[: mission["max_parallel_agents"]]
        mission["status"] = "RUNNING"
        self.store.save_mission(mission, mission["tasks"])

        total_cost = float(mission.get("cost_usd") or 0.0)
        total_tokens = int(mission.get("tokens_used") or 0)
        tasks = list(mission["tasks"])

        for idx, task in enumerate(tasks):
            if task["status"] == "COMPLETED":
                continue
            with self._control_lock:
                if mission_id in self._cancelled:
                    mission["status"] = "CANCELLED"
                    task["status"] = "CANCELLED"
                    continue
                if mission_id in self._paused:
                    mission["status"] = "PAUSED"
                    self.store.save_mission(mission, tasks)
                    return self.inspect_mission(project_id=project_id, mission_id=mission_id)

            if total_cost >= float(mission["max_cost_usd"]):
                task["status"] = "BUDGET_EXCEEDED"
                task["error"] = f"Mission budget ${mission['max_cost_usd']:.2f} exhausted"
                mission["status"] = "BUDGET_EXCEEDED"
                continue

            host = mission["assigned_hosts"][idx % len(mission["assigned_hosts"])]
            task["assigned_host"] = host
            tmeta = task_meta.get(task["task_id"]) or {}

            rag_hits = self._gather_rag_hits(
                project_id=project_id,
                mission_id=mission_id,
                kb_id=mission.get("kb_id"),
                query=task["prompt"],
            )
            rag_block = (
                "\n\nPer-Mission & Knowledge Base context:\n"
                + "\n".join(f"- [{h['title']}] {h['text'][:280]}" for h in rag_hits)
                if rag_hits
                else ""
            )
            res = self.router.route(
                project_id=project_id,
                model=mission["model"],
                task_class=str(tmeta.get("task_class") or task["role"]),
                fast_model=str(opts.get("fast_model") or ""),
                reasoning_model=str(opts.get("reasoning_model") or ""),
                messages=[
                    {
                        "role": "system",
                        "content": (
                            f"You are agent '{task['role']}' on host '{host}' inside isolated Scion workspace "
                            f"'missions/{mission_id}' for mission '{mission['title']}'."
                        ),
                    },
                    {"role": "user", "content": f"{task['prompt']}{rag_block}"},
                ],
                consumer=f"mission:{mission_id}",
                ref_id=task["task_id"],
            )

            # Commit agent file edits into the mission's isolated Scion worktree & incrementally re-index rag.db
            updates = dict(tmeta.get("file_updates") or {})
            if sandbox.base_dir.is_dir():
                artifact_path = f"outputs/{task['seq']:02d}_{task['role']}.md"
                updates.setdefault(artifact_path, f"# {task['role']} ({host})\n\n{res['content']}\n")
                sandbox.commit_changeset(
                    agent_role=task["role"],
                    summary=f"{task['role']} completed task {task['task_id']}",
                    file_updates=updates,
                    lesson=f"{task['role']} ran on {res['model']} ({res.get('tier', 'default')}) -> {len(updates)} file(s)",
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
            mission["cost_usd"] = total_cost
            mission["tokens_used"] = total_tokens
            self.store.save_mission(mission, tasks)

        # Autonomous Verify & Repair Loop inside mission's isolated Scion worktree
        repair_report = {"passed": True, "rounds": 0, "errors": []}
        if mission["status"] == "RUNNING" and sandbox.base_dir.is_dir():
            max_rounds = int(opts.get("max_repair_rounds", 1))
            for r_idx in range(max_rounds + 1):
                check = sandbox.verify_worktree()
                repair_report = {"passed": check["passed"], "rounds": r_idx, "errors": check["errors"]}
                if check["passed"] or r_idx == max_rounds or total_cost >= float(mission["max_cost_usd"]):
                    break
                rep_res = self.router.route(
                    project_id=project_id,
                    model=mission["model"],
                    task_class="repair",
                    reasoning_model=str(opts.get("reasoning_model") or ""),
                    messages=[
                        {"role": "system", "content": f"Autonomous repair agent for Scion branch missions/{mission_id}."},
                        {"role": "user", "content": f"Verification failed with errors: {check['errors']}. Propose fix."},
                    ],
                    consumer=f"mission:{mission_id}",
                    ref_id=f"{mission_id}-repair-{r_idx + 1}",
                )
                sandbox.commit_changeset(
                    agent_role="autonomous-repair",
                    summary=f"Repair round {r_idx + 1}",
                    file_updates={f"outputs/repair_round_{r_idx + 1}.md": rep_res["content"]},
                    lesson=f"Auto-repair round {r_idx + 1} addressed {len(check['errors'])} verification error(s)",
                )
                total_cost = round(total_cost + float(rep_res["cost_usd"]), 6)
                total_tokens += int(rep_res["total_tokens"])

        if mission["status"] not in ("BUDGET_EXCEEDED", "CANCELLED", "PAUSED"):
            summary_parts = [f"[{t['role']} @ {t['assigned_host']}]: {t['output_text'][:180]}" for t in tasks]
            mission["final_summary"] = "\n".join(summary_parts)
            mission["status"] = "COMPLETED"

        mission["cost_usd"] = total_cost
        mission["tokens_used"] = total_tokens
        self.store.save_mission(mission, tasks)
        out = self.inspect_mission(project_id=project_id, mission_id=mission_id)
        out["verification"] = repair_report
        return out

    def dispatch_mission(self, *, project_id: int, mission_id: str, background: bool = False) -> dict[str, Any]:
        mission = self.store.get_mission(mission_id=mission_id, project_id=project_id)
        if mission["status"] == "CANCELLED":
            raise ValueError(f"Mission {mission_id!r} was cancelled and cannot be dispatched")
        with self._control_lock:
            self._paused.discard(mission_id)

        target = self.infra.verify_target(
            project_id=project_id,
            site=mission["target_site"],
            target_kind=mission["target_kind"],
        )
        hosts = list(target.get("hosts") or [f"{mission['target_site']}-worker-1"])

        if background:
            mission["status"] = "RUNNING"
            mission["assigned_hosts"] = hosts[: mission["max_parallel_agents"]]
            self.store.save_mission(mission, mission["tasks"])
            threading.Thread(
                target=self._execute_mission_sync,
                kwargs={"project_id": project_id, "mission_id": mission_id, "hosts": hosts},
                daemon=True,
            ).start()
            return self.inspect_mission(project_id=project_id, mission_id=mission_id)

        return self._execute_mission_sync(project_id=project_id, mission_id=mission_id, hosts=hosts)

    def pause_mission(self, *, project_id: int, mission_id: str) -> dict[str, Any]:
        mission = self.store.get_mission(mission_id=mission_id, project_id=project_id)
        with self._control_lock:
            self._paused.add(mission_id)
        if mission["status"] in ("PLANNED", "RUNNING"):
            mission["status"] = "PAUSED"
            self.store.save_mission(mission, mission["tasks"])
        return self.inspect_mission(project_id=project_id, mission_id=mission_id)

    def resume_mission(self, *, project_id: int, mission_id: str, background: bool = False) -> dict[str, Any]:
        with self._control_lock:
            self._paused.discard(mission_id)
        return self.dispatch_mission(project_id=project_id, mission_id=mission_id, background=background)

    def cancel_mission(self, *, project_id: int, mission_id: str) -> dict[str, Any]:
        mission = self.store.get_mission(mission_id=mission_id, project_id=project_id)
        with self._control_lock:
            self._cancelled.add(mission_id)
            self._paused.discard(mission_id)
        mission["status"] = "CANCELLED"
        tasks = list(mission["tasks"])
        for t in tasks:
            if t["status"] in ("QUEUED", "RUNNING"):
                t["status"] = "CANCELLED"
        self.store.save_mission(mission, tasks)
        return self.inspect_mission(project_id=project_id, mission_id=mission_id)

    def query_mission_rag(self, *, project_id: int, mission_id: str, query: str, top_k: int = 5) -> dict[str, Any]:
        self.store.get_mission(mission_id=mission_id, project_id=project_id)
        sandbox = self.workspaces.get(mission_id)
        hits = sandbox.query_rag(query=query, top_k=top_k)
        return {"project_id": project_id, "mission_id": mission_id, "kb_id": f"mission:{mission_id}", "query": query, "hits": hits}

    def export_mission_patch(self, *, project_id: int, mission_id: str) -> dict[str, Any]:
        self.store.get_mission(mission_id=mission_id, project_id=project_id)
        archived = self.store.get_mission_archive(mission_id=mission_id, project_id=project_id)
        sandbox = self.workspaces.get(mission_id)
        if sandbox.base_dir.is_dir():
            return sandbox.export_patch()
        if archived is not None:
            return archived
        return {"mission_id": mission_id, "branch": f"missions/{mission_id}", "changesets": [], "agent_memory": {}, "unified_diff": ""}

    def archive_mission(self, *, project_id: int, mission_id: str) -> dict[str, Any]:
        mission = self.store.get_mission(mission_id=mission_id, project_id=project_id)
        sandbox = self.workspaces.get(mission_id)
        patch = sandbox.export_patch() if sandbox.base_dir.is_dir() else {
            "branch": f"missions/{mission_id}",
            "unified_diff": "",
            "changesets": [],
            "agent_memory": {},
        }
        archived = self.store.save_mission_archive(
            mission_id=mission_id,
            project_id=project_id,
            branch=patch["branch"],
            unified_diff=patch["unified_diff"],
            changesets=patch["changesets"],
            agent_memory=patch["agent_memory"],
        )
        cleaned = sandbox.cleanup()
        if mission["status"] in ("COMPLETED", "CANCELLED"):
            mission["status"] = "ARCHIVED"
            self.store.save_mission(mission, mission["tasks"])
        return {**archived, "sandbox_cleaned": cleaned}

    def list_missions(self, *, project_id: int) -> list[dict[str, Any]]:
        items = self.store.list_missions(project_id=project_id)
        for item in items:
            sb = self.workspaces.get(item["mission_id"]).status()
            item["rag_chunks"] = sb["rag_chunks"]
            item["changesets"] = sb["changesets_count"]
        return items

    def inspect_mission(self, *, project_id: int, mission_id: str) -> dict[str, Any]:
        out = self.store.get_mission(mission_id=mission_id, project_id=project_id)
        out["workspace"] = self.workspaces.get(mission_id).status()
        return out
