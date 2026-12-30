"""Scion Agent-Native VCS & Mission Coordinator RuntimeEnginePort adapter (`scion-v03`).

When `XGPU_SCION_URL` is configured (e.g. `http://void:8766`), dispatches real control actions
(`plan`, `start`, `pause`, `stop`) and reads live mission/changeset state from Scion's HTTP API
(`GET /state`, `POST /control` with `X-Scion: control`). When `XGPU_SCION_URL` is unset, acts
as an honest deterministic offline stand-in so unit tests and standalone labs run cleanly.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from xgpu_harness.domain import ApprovedArtifactRef, EngineDescriptor, RuntimeCapability


class ScionRuntimeEngineAdapter:
    """Swappable RuntimeEnginePort integrating TBS093A/scion (Git-for-Agents + Smart Scheduler)."""

    def __init__(self, *, scion_url: str = "", timeout: float = 15.0) -> None:
        self.scion_url = scion_url.strip().rstrip("/")
        self.timeout = timeout
        self._state: dict[str, str] = {}
        self._events: dict[str, list[dict[str, Any]]] = {}
        self._descriptor = EngineDescriptor(
            engine_id="scion-v03",
            adapter_id="scion-adapter",
            adapter_revision="0.3.0",
            name="Scion Agent VCS & Mission Coordinator (v0.3)",
            supported_targets=("vm", "bare-metal", "kubernetes"),
            required_scopes=("harness:deploy", "harness:read", "harness:stop"),
            capabilities=frozenset(
                {
                    RuntimeCapability.START,
                    RuntimeCapability.STOP,
                    RuntimeCapability.STATUS,
                    RuntimeCapability.HEALTH,
                    RuntimeCapability.EVENTS,
                    RuntimeCapability.PAUSE,
                    RuntimeCapability.CHECKPOINT,
                    RuntimeCapability.EXPORT,
                    RuntimeCapability.TOOLS,
                }
            ),
            config_schema={
                "type": "object",
                "properties": {
                    "goal": {"type": "string"},
                    "project": {"type": "string"},
                    "memory_ids": {"type": "array", "items": {"type": "string"}},
                },
            },
            approved_artifact_ref=ApprovedArtifactRef(
                repo_url="https://github.com/TBS093A/scion",
                commit_sha="10666aa000000000000000000000000000000000",
                artifact_digest="sha256:" + "5" * 64,
                adapter_version="0.3.0",
                runtime_profile="untrusted_workload",
            ),
        )

    def _origin_header(self) -> str:
        parsed = urllib.parse.urlsplit(self.scion_url)
        return f"{parsed.scheme}://{parsed.netloc}"

    def _post_control(self, body: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.scion_url}/control",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Origin": self._origin_header(),
                "X-Scion": "control",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _get_state(self, mission_id: str = "") -> dict[str, Any]:
        url = f"{self.scion_url}/state"
        if mission_id:
            url += f"?id={urllib.parse.quote(mission_id)}"
        with urllib.request.urlopen(url, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def descriptor(self) -> EngineDescriptor:
        return self._descriptor

    def start(self, *, deployment_id: str, config: dict[str, Any]) -> dict[str, Any]:
        remote: dict[str, Any] | None = None
        if self.scion_url:
            goal = str(config.get("goal") or f"Harness deployment {deployment_id}")
            remote = self._post_control({"action": "plan", "goal": goal, "memory_ids": config.get("memory_ids") or []})
        self._state[deployment_id] = "RUNNING"
        self._events.setdefault(deployment_id, []).append(
            {"event": "started", "engine": "scion-v03", "mode": "remote" if self.scion_url else "local-stub"}
        )
        return {"deployment_id": deployment_id, "state": "RUNNING", "scion": remote}

    def stop(self, *, deployment_id: str) -> dict[str, Any]:
        if self.scion_url:
            try:
                self._post_control({"action": "stop", "id": deployment_id})
            except (urllib.error.URLError, urllib.error.HTTPError):
                pass
        self._state[deployment_id] = "STOPPED"
        self._events.setdefault(deployment_id, []).append({"event": "stopped", "engine": "scion-v03"})
        return {"deployment_id": deployment_id, "state": "STOPPED"}

    def pause(self, *, deployment_id: str) -> dict[str, Any]:
        if self.scion_url:
            try:
                self._post_control({"action": "pause", "id": deployment_id})
            except (urllib.error.URLError, urllib.error.HTTPError):
                pass
        self._state[deployment_id] = "PAUSED"
        self._events.setdefault(deployment_id, []).append({"event": "paused", "engine": "scion-v03"})
        return {"deployment_id": deployment_id, "state": "PAUSED"}

    def status(self, *, deployment_id: str) -> dict[str, Any]:
        remote = None
        if self.scion_url:
            try:
                remote = self._get_state(deployment_id)
            except (urllib.error.URLError, urllib.error.HTTPError):
                remote = None
        return {"deployment_id": deployment_id, "state": self._state.get(deployment_id, "UNKNOWN"), "scion": remote}

    def health(self) -> dict[str, Any]:
        if self.scion_url:
            try:
                state = self._get_state()
                return {"engine_id": "scion-v03", "healthy": True, "mode": "remote", "repo": state.get("repo")}
            except (urllib.error.URLError, urllib.error.HTTPError) as exc:
                return {"engine_id": "scion-v03", "healthy": False, "mode": "remote", "error": str(exc)}
        return {"engine_id": "scion-v03", "healthy": True, "mode": "local-stub"}

    def events(self, *, deployment_id: str) -> list[dict[str, Any]]:
        return list(self._events.get(deployment_id, ()))

    def export_session(self, *, session_id: str) -> dict[str, Any]:
        return {"session_id": session_id, "engine_id": "scion-v03", "format": "scion-changeset-v03"}
