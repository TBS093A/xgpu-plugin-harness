"""HTTP adapters for xgpu-infra capabilities and Core Serving OpenAI LLM endpoints (HAR01, PLG03)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

from xgpu_harness.ports import InfraTargetNotFoundError


@dataclass(frozen=True)
class LlmCompletionResult:
    content: str
    model: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


class CoreLlmPort(Protocol):
    """Port dispatching completions to LLMs served from the XGPU Core Model Registry."""

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> LlmCompletionResult: ...


class DeterministicLocalLlmAdapter:
    """Honest offline/dev stand-in for CoreLlmPort when XGPU_CORE_URL is not configured.

    Produces deterministic structured summaries without calling an external LLM so unit tests and
    offline local labs run reproducibly. In production, configure XGPU_CORE_URL + XGPU_CORE_TOKEN
    to route completions to Core Serving OpenAI `/v1/chat/completions`.
    """

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> LlmCompletionResult:
        t0 = time.monotonic()
        user_text = " ".join(m.get("content", "") for m in messages if m.get("role") == "user").strip()
        prompt_tokens = max(8, sum(len(m.get("content", "").split()) for m in messages) * 2)
        snippet = user_text[:220] if user_text else "empty task"
        content = f"[{model}] Completed governed agent task: {snippet}"
        completion_tokens = max(12, len(content.split()) * 2)
        return LlmCompletionResult(
            content=content,
            model=model,
            provider="xgpu-core-local-stub",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=round((time.monotonic() - t0) * 1000.0 + 1.5, 2),
        )


class HttpCoreLlmAdapter:
    """Production adapter routing agent completions to XGPU Core Serving `/v1/chat/completions`."""

    def __init__(self, *, core_url: str, token: str, timeout: float = 120.0) -> None:
        self.core_url = core_url.rstrip("/")
        self.token = token.strip()
        self.timeout = timeout

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> LlmCompletionResult:
        t0 = time.monotonic()
        payload = json.dumps(
            {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.core_url}/v1/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError) as exc:
            raise RuntimeError(f"Core Serving LLM completion failed for model={model!r}: {exc}") from exc

        choices = data.get("choices") or []
        content = (((choices[0] if choices else {}).get("message") or {}).get("content")) or ""
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or max(1, sum(len(m.get("content", "").split()) for m in messages)))
        completion_tokens = int(usage.get("completion_tokens") or max(1, len(content.split())))
        return LlmCompletionResult(
            content=content,
            model=str(data.get("model") or model),
            provider="xgpu-core-serving",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=round((time.monotonic() - t0) * 1000.0, 2),
        )


class HttpInfraEnvironmentProvider:
    """Production InfraEnvironmentProvider calling xgpu-infra strictly via PLG03 `infra.inventory.read`.

    Supports both Core's sanctioned PLG03 proxy (`POST {core_url}/plugins/xgpu-infra/capabilities/infra.inventory.read`)
    and direct plugin URL (`infra_url`) for isolated tests.
    """

    def __init__(
        self,
        *,
        infra_url: str = "",
        delegation_token: str = "",
        core_url: str = "",
        core_token: str = "",
        timeout: float = 15.0,
    ) -> None:
        self.infra_url = infra_url.rstrip("/")
        self.delegation_token = delegation_token
        self.core_url = core_url.rstrip("/")
        self.core_token = core_token.strip()
        self.timeout = timeout

    def _fetch_inventory(self, *, project_id: int) -> dict[str, Any]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.core_url and self.core_token:
            url = f"{self.core_url}/plugins/xgpu-infra/capabilities/infra.inventory.read"
            headers["Authorization"] = f"Bearer {self.core_token}"
            body: dict[str, Any] = {
                "project_id": project_id,
                "caller_plugin_id": "xgpu-harness",
                "payload": {"project_id": project_id},
            }
        else:
            url = f"{self.infra_url}/capabilities/infra.inventory.read"
            if self.delegation_token:
                headers["Authorization"] = f"Bearer {self.delegation_token}"
            body = {"project_id": project_id}
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data.get("output") if isinstance(data, dict) and "output" in data else data
        except (urllib.error.URLError, urllib.error.HTTPError) as exc:
            raise InfraTargetNotFoundError(f"xgpu-infra inventory lookup failed: {exc}") from exc

    def list_consumer_hosts(self, *, project_id: int, site: str, consumer: str = "harness") -> list[dict[str, Any]]:
        inv = self._fetch_inventory(project_id=project_id)
        machines = inv.get("machines") or inv.get("items") or []
        hosts = [
            m
            for m in machines
            if (not site or m.get("site") == site or m.get("site_name") == site)
            and m.get("consumer") in (consumer, None, "")
            and (m.get("online", True) is not False)
            and str(m.get("status", "ONLINE")).upper() not in ("OFFLINE", "RETIRED", "DESTROYED")
        ]
        return hosts

    def verify_target(self, *, project_id: int, site: str, target_kind: str) -> dict[str, Any]:
        hosts = self.list_consumer_hosts(project_id=project_id, site=site, consumer="harness")
        if not hosts:
            raise InfraTargetNotFoundError(
                f"No authorized online harness hosts found in xgpu-infra for project={project_id}, site={site!r}"
            )
        return {
            "project_id": project_id,
            "site": site,
            "target_kind": target_kind,
            "online": True,
            "hosts": [h.get("hostname") or h.get("name") or h.get("id") for h in hosts],
        }
