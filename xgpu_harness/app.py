"""Out-of-process FastAPI plugin service for xgpu-harness: Bots, Multi-Agent Swarm Missions, RAG, LLM Router & FinOps."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from xgpu_harness.adapters import (
    CoreLlmPort,
    DeterministicLocalLlmAdapter,
    HttpCoreLlmAdapter,
    HttpInfraEnvironmentProvider,
)
from xgpu_harness.delegation import (
    DelegationAuthError,
    extract_bearer_token,
    is_delegation_secret_required,
    require_delegation_secret_on_startup,
    resolve_delegation_secret,
    verify_delegation_token,
)
from xgpu_harness.engines import (
    EngineCatalog,
    FakeRuntimeEngineAdapter,
    MinimalWorkerRuntimeAdapter,
    OpenClawRuntimeAdapter,
    SubprocessRuntimeEngineAdapter,
)
from xgpu_harness.governance import GovernanceDeniedError
from xgpu_harness.missions import MissionSwarmOrchestrator
from xgpu_harness.ports import (
    AdmissionBlockedError,
    InfraEnvironmentProvider,
    InfraTargetNotFoundError,
    InMemoryAdmissionVerifier,
    InMemoryInfraProvider,
    UnsupportedCapabilityError,
)
from xgpu_harness.rag import KnowledgeBaseService
from xgpu_harness.rag_local import RagLocalSqliteAdapter
from xgpu_harness.router import GovernedLlmRouter
from xgpu_harness.scion_engine import ScionRuntimeEngineAdapter
from xgpu_harness.service import HarnessService
from xgpu_harness.store import HarnessStore

MANIFEST_PATH = Path(__file__).resolve().parent.parent / "plugin.manifest.json"


class OperationExecuteIn(BaseModel):
    operation_id: str = Field(default="")
    operation_name: str
    input: dict[str, Any] = Field(default_factory=dict)


def _ok(step: str, output: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": "SUCCEEDED",
        "progress": 1.0,
        "steps": [{"name": step, "status": "SUCCEEDED"}],
        "output": output,
    }


def _build_default_infra() -> InfraEnvironmentProvider:
    core_url = (os.getenv("XGPU_CORE_URL") or "").strip()
    core_token = (os.getenv("XGPU_CORE_TOKEN") or "").strip()
    if core_url and core_token:
        return HttpInfraEnvironmentProvider(core_url=core_url, core_token=core_token)
    infra_url = (os.getenv("XGPU_INFRA_URL") or "").strip()
    if infra_url:
        return HttpInfraEnvironmentProvider(
            infra_url=infra_url,
            delegation_token=(os.getenv("XGPU_INFRA_DELEGATION_TOKEN") or "").strip(),
        )
    return InMemoryInfraProvider()


def _build_default_llm() -> CoreLlmPort:
    core_url = (os.getenv("XGPU_CORE_URL") or "").strip()
    core_token = (os.getenv("XGPU_CORE_TOKEN") or "").strip()
    if core_url and core_token:
        return HttpCoreLlmAdapter(core_url=core_url, token=core_token)
    return DeterministicLocalLlmAdapter()


def build_default_service() -> HarnessService:
    catalog = EngineCatalog()
    for adapter in (
        ScionRuntimeEngineAdapter(scion_url=(os.getenv("XGPU_SCION_URL") or "").strip()),
        OpenClawRuntimeAdapter(),
        MinimalWorkerRuntimeAdapter(),
        SubprocessRuntimeEngineAdapter(),
        FakeRuntimeEngineAdapter(),
    ):
        catalog.register(adapter)
    infra = _build_default_infra()
    admission = InMemoryAdmissionVerifier()
    return HarnessService(catalog=catalog, infra=infra, admission=admission)


def _build_operation_handlers(
    svc: HarnessService,
    rag: KnowledgeBaseService,
    router: GovernedLlmRouter,
    missions: MissionSwarmOrchestrator,
) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    return {
        "harness.list_engines": lambda _inp: _ok("list_engines", {"engines": svc.catalog.list_descriptors()}),
        "harness.inspect_engine": lambda inp: _ok(
            "inspect_engine",
            svc.catalog.get_adapter(str(inp["engine_id"])).descriptor().to_dict(),
        ),
        "harness.define_bot": lambda inp: _ok(
            "define_bot",
            svc.define_bot(
                bot_id=str(inp["bot_id"]),
                project_id=int(inp["project_id"]),
                name=str(inp["name"]),
                provider=str(inp.get("provider") or "xgpu-core"),
                model=str(inp["model"]),
                model_revision=str(inp.get("model_revision") or "latest"),
                engine_id=str(inp.get("engine_id") or "minimal-worker-v1"),
                target_site=str(inp.get("target_site") or "local-lab"),
                target_kind=str(inp.get("target_kind") or "vm"),
                tools=tuple(inp.get("tools") or ("repo.read",)),
                config=dict(inp.get("config") or {}),
            ).to_dict(),
        ),
        "harness.list_bots": lambda inp: _ok(
            "list_bots",
            {"items": svc.list_bots(project_id=int(inp["project_id"]) if inp.get("project_id") is not None else None)},
        ),
        "harness.plan_deployment": lambda inp: _ok(
            "plan_deployment",
            svc.plan_deployment(
                bot_id=str(inp["bot_id"]),
                engine_id=str(inp["engine_id"]),
                project_id=int(inp["project_id"]),
                target_site=str(inp["target_site"]),
                target_kind=str(inp.get("target_kind", "vm")),
            ),
        ),
        "harness.deploy_bot": lambda inp: _ok(
            "deploy_bot",
            svc.deploy_bot(
                bot_id=str(inp["bot_id"]),
                engine_id=str(inp["engine_id"]),
                project_id=int(inp["project_id"]),
                target_site=str(inp["target_site"]),
                target_kind=str(inp.get("target_kind", "vm")),
            ).to_dict(),
        ),
        "harness.inspect_session": lambda inp: _ok(
            "inspect_session",
            svc.inspect_session(session_id=str(inp["session_id"]), project_id=int(inp["project_id"])),
        ),
        "harness.update_policy": lambda inp: _ok(
            "update_policy",
            svc.update_policy(
                bot_id=str(inp["bot_id"]),
                project_id=int(inp["project_id"]),
                allowed_models=inp.get("allowed_models"),
                allowed_tools=inp.get("allowed_tools"),
                max_cost_usd=inp.get("max_cost_usd"),
            ),
        ),
        "harness.stop_bot": lambda inp: _ok(
            "stop_bot",
            svc.stop_bot(deployment_id=str(inp["deployment_id"]), project_id=int(inp["project_id"])).to_dict(),
        ),
        # --- Multi-Agent Swarm Missions (Per-Mission RAG + Scion + Async + Repair) ---
        "harness.create_mission": lambda inp: _ok(
            "create_mission",
            missions.create_mission(
                project_id=int(inp["project_id"]),
                title=str(inp["title"]),
                objective=str(inp["objective"]),
                model=str(inp["model"]),
                target_site=str(inp["target_site"]),
                target_kind=str(inp.get("target_kind") or "vm"),
                kb_id=str(inp["kb_id"]) if inp.get("kb_id") else None,
                tasks=list(inp.get("tasks") or []) or None,
                max_cost_usd=float(inp.get("max_cost_usd", 5.0)),
                max_parallel_agents=int(inp.get("max_parallel_agents", 4)),
                fast_model=str(inp.get("fast_model") or ""),
                reasoning_model=str(inp.get("reasoning_model") or ""),
                seed_files=dict(inp.get("seed_files") or {}) or None,
                repo_url=str(inp.get("repo_url") or ""),
                base_branch=str(inp.get("base_branch") or ""),
                verify_command=str(inp.get("verify_command") or ""),
                max_repair_rounds=int(inp.get("max_repair_rounds", 1)),
                isolated_workspace=bool(inp.get("isolated_workspace", True)),
                require_plan_approval=bool(inp.get("require_plan_approval", False)),
            ),
        ),
        "harness.approve_mission_plan": lambda inp: _ok(
            "approve_mission_plan",
            missions.approve_mission_plan(project_id=int(inp["project_id"]), mission_id=str(inp["mission_id"])),
        ),
        "harness.dispatch_mission": lambda inp: _ok(
            "dispatch_mission",
            missions.dispatch_mission(
                project_id=int(inp["project_id"]),
                mission_id=str(inp["mission_id"]),
                background=bool(inp.get("background", False)),
            ),
        ),
        "harness.pause_mission": lambda inp: _ok(
            "pause_mission",
            missions.pause_mission(project_id=int(inp["project_id"]), mission_id=str(inp["mission_id"])),
        ),
        "harness.resume_mission": lambda inp: _ok(
            "resume_mission",
            missions.resume_mission(
                project_id=int(inp["project_id"]),
                mission_id=str(inp["mission_id"]),
                background=bool(inp.get("background", False)),
            ),
        ),
        "harness.list_missions": lambda inp: _ok(
            "list_missions",
            {"items": missions.list_missions(project_id=int(inp["project_id"]))},
        ),
        "harness.inspect_mission": lambda inp: _ok(
            "inspect_mission",
            missions.inspect_mission(project_id=int(inp["project_id"]), mission_id=str(inp["mission_id"])),
        ),
        "harness.cancel_mission": lambda inp: _ok(
            "cancel_mission",
            missions.cancel_mission(project_id=int(inp["project_id"]), mission_id=str(inp["mission_id"])),
        ),
        "harness.mission_rag_query": lambda inp: _ok(
            "mission_rag_query",
            missions.query_mission_rag(
                project_id=int(inp["project_id"]),
                mission_id=str(inp["mission_id"]),
                query=str(inp["query"]),
                top_k=int(inp.get("top_k", 5)),
            ),
        ),
        "harness.mission_export_patch": lambda inp: _ok(
            "mission_export_patch",
            missions.export_mission_patch(project_id=int(inp["project_id"]), mission_id=str(inp["mission_id"])),
        ),
        "harness.archive_mission": lambda inp: _ok(
            "archive_mission",
            missions.archive_mission(project_id=int(inp["project_id"]), mission_id=str(inp["mission_id"])),
        ),
        # --- Built-in RAG / Knowledge Bases ---
        "harness.kb_create": lambda inp: _ok(
            "kb_create",
            rag.create_kb(
                project_id=int(inp["project_id"]),
                name=str(inp["name"]),
                kb_id=str(inp["kb_id"]) if inp.get("kb_id") else None,
                description=str(inp.get("description") or ""),
                chunk_size=int(inp.get("chunk_size", 600)),
                chunk_overlap=int(inp.get("chunk_overlap", 80)),
            ),
        ),
        "harness.kb_list": lambda inp: _ok(
            "kb_list",
            {"items": rag.list_kbs(project_id=int(inp["project_id"]))},
        ),
        "harness.kb_ingest": lambda inp: _ok(
            "kb_ingest",
            rag.ingest_document(
                project_id=int(inp["project_id"]),
                kb_id=str(inp["kb_id"]),
                title=str(inp["title"]),
                content=str(inp["content"]),
                doc_id=str(inp["doc_id"]) if inp.get("doc_id") else None,
                metadata=dict(inp.get("metadata") or {}),
            ),
        ),
        "harness.kb_query": lambda inp: _ok(
            "kb_query",
            rag.query(
                project_id=int(inp["project_id"]),
                query=str(inp["query"]),
                kb_id=str(inp["kb_id"]) if inp.get("kb_id") else None,
                top_k=int(inp.get("top_k", 5)),
            ),
        ),
        # --- Governed LLM Router & Hosting FinOps ---
        "harness.llm_route": lambda inp: _ok(
            "llm_route",
            router.route(
                project_id=int(inp["project_id"]),
                model=str(inp["model"]),
                messages=list(inp["messages"]),
                consumer=str(inp.get("consumer") or "harness"),
                ref_id=str(inp.get("ref_id") or ""),
                temperature=float(inp.get("temperature", 0.2)),
                max_tokens=int(inp.get("max_tokens", 512)),
                use_cache=bool(inp.get("use_cache", True)),
                task_class=str(inp.get("task_class") or ""),
                fast_model=str(inp.get("fast_model") or ""),
                reasoning_model=str(inp.get("reasoning_model") or ""),
            ),
        ),
        "harness.finops_summary": lambda inp: _ok(
            "finops_summary",
            router.finops_summary(project_id=int(inp["project_id"])),
        ),
    }


def create_app(
    service: HarnessService | None = None,
    *,
    store: HarnessStore | None = None,
    llm: CoreLlmPort | None = None,
    delegation_secret: str | None = None,
    _defer_startup_check: bool = False,
) -> FastAPI:
    if not _defer_startup_check:
        require_delegation_secret_on_startup(delegation_secret)
    svc = service or build_default_service()
    db_store = store or HarnessStore(os.getenv("XGPU_HARNESS_DB_PATH") or ":memory:")
    rag_local_path = (os.getenv("XGPU_RAG_LOCAL_DB") or "").strip()
    rag_local_adapter = RagLocalSqliteAdapter(rag_local_path) if rag_local_path else None
    rag_svc = KnowledgeBaseService(db_store, rag_local=rag_local_adapter)
    llm_router = GovernedLlmRouter(store=db_store, llm=llm or _build_default_llm(), cache=svc.cache)
    mission_orch = MissionSwarmOrchestrator(store=db_store, infra=svc.infra, router=llm_router, rag=rag_svc)
    handlers = _build_operation_handlers(svc, rag_svc, llm_router, mission_orch)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    op_scopes = {
        op["name"]: tuple(op.get("required_scopes") or ())
        for op in manifest.get("operations", [])
    }
    cap_scopes = {
        cap["name"]: tuple(cap.get("required_scopes") or ())
        for cap in manifest.get("capabilities", [])
    }

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        require_delegation_secret_on_startup(delegation_secret)
        yield

    app = FastAPI(title="xgpu-harness", version=manifest["version"], lifespan=_lifespan)
    app.state.harness_service = svc
    app.state.store = db_store
    app.state.rag_service = rag_svc
    app.state.llm_router = llm_router
    app.state.mission_orchestrator = mission_orch

    def _enforce_delegation(
        authorization: str | None,
        *,
        required_scopes: tuple[str, ...],
        project_id: int | None = None,
    ) -> None:
        secret = resolve_delegation_secret(delegation_secret)
        if secret is None:
            if is_delegation_secret_required():
                raise HTTPException(status_code=503, detail="Delegation secret is required in production")
            return
        token = extract_bearer_token(authorization)
        if not token:
            raise HTTPException(status_code=401, detail="Missing Bearer delegation token")
        try:
            verify_delegation_token(
                token,
                secret=secret,
                expected_audience=manifest["id"],
                expected_project_id=project_id,
                required_scopes=required_scopes,
            )
        except DelegationAuthError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "plugin_id": manifest["id"],
            "version": manifest["version"],
            "engines": [e["engine_id"] for e in svc.catalog.list_descriptors()],
        }

    @app.get("/manifest")
    def get_manifest() -> dict[str, Any]:
        return manifest

    @app.post("/operations/execute")
    def execute_operation(
        req: OperationExecuteIn,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        op = req.operation_name
        inp = req.input or {}
        pid = int(inp["project_id"]) if inp.get("project_id") is not None else None
        _enforce_delegation(authorization, required_scopes=op_scopes.get(op, ()), project_id=pid)
        handler = handlers.get(op)
        if handler is None:
            raise HTTPException(status_code=404, detail=f"Unsupported operation: {op}")
        try:
            return handler(inp)
        except (AdmissionBlockedError, InfraTargetNotFoundError, GovernanceDeniedError) as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except UnsupportedCapabilityError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/capabilities/{capability_name}")
    def invoke_capability(
        capability_name: str,
        payload: dict[str, Any] | None = None,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        body = payload or {}
        pid = int(body["project_id"]) if body.get("project_id") is not None else None
        _enforce_delegation(
            authorization,
            required_scopes=cap_scopes.get(capability_name, ("harness:read",)),
            project_id=pid,
        )
        try:
            if capability_name == "harness.engines.catalog":
                return {"engines": svc.catalog.list_descriptors()}
            if capability_name == "harness.rag.query":
                if body.get("mission_id"):
                    return mission_orch.query_mission_rag(
                        project_id=int(body["project_id"]),
                        mission_id=str(body["mission_id"]),
                        query=str(body["query"]),
                        top_k=int(body.get("top_k", 5)),
                    )
                return rag_svc.query(
                    project_id=int(body["project_id"]),
                    query=str(body["query"]),
                    kb_id=str(body["kb_id"]) if body.get("kb_id") else None,
                    top_k=int(body.get("top_k", 5)),
                )
            if capability_name == "harness.llm.route":
                return llm_router.route(
                    project_id=int(body["project_id"]),
                    model=str(body["model"]),
                    messages=list(body["messages"]),
                    consumer=str(body.get("consumer") or "plugin"),
                    ref_id=str(body.get("ref_id") or ""),
                    temperature=float(body.get("temperature", 0.2)),
                    max_tokens=int(body.get("max_tokens", 512)),
                    use_cache=bool(body.get("use_cache", True)),
                    task_class=str(body.get("task_class") or ""),
                    fast_model=str(body.get("fast_model") or ""),
                    reasoning_model=str(body.get("reasoning_model") or ""),
                )
        except GovernanceDeniedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        raise HTTPException(status_code=404, detail=f"Unknown capability: {capability_name}")

    return app


app = create_app(_defer_startup_check=True)
