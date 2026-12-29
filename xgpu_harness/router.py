"""Governed LLM Router & Hosting FinOps ledger exported as PLG03 capability `harness.llm.route`."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from xgpu_harness.adapters import CoreLlmPort, DeterministicLocalLlmAdapter
from xgpu_harness.governance import GovernanceDeniedError
from xgpu_harness.ports import CacheKey, CacheProviderPort, ExactContextCache
from xgpu_harness.store import HarnessStore

# Approximate self-hosted GPU amortized cost per 1M tokens (power + depreciation) for FinOps telemetry
_DEFAULT_COST_PER_1M_INPUT = 0.15
_DEFAULT_COST_PER_1M_OUTPUT = 0.45


def _estimate_cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    return round(
        (prompt_tokens / 1_000_000.0) * _DEFAULT_COST_PER_1M_INPUT
        + (completion_tokens / 1_000_000.0) * _DEFAULT_COST_PER_1M_OUTPUT,
        6,
    )


class GovernedLlmRouter:
    """Routes completions to Core Model Registry LLMs with HAR04 cache + FinOps cost tracking."""

    def __init__(
        self,
        *,
        store: HarnessStore,
        llm: CoreLlmPort | None = None,
        cache: CacheProviderPort | None = None,
        allowed_models: tuple[str, ...] = (),
    ) -> None:
        self.store = store
        self.llm: CoreLlmPort = llm or DeterministicLocalLlmAdapter()
        self.cache: CacheProviderPort = cache or ExactContextCache()
        self.allowed_models = allowed_models

    def route(
        self,
        *,
        project_id: int,
        model: str,
        messages: list[dict[str, str]],
        consumer: str = "harness",
        ref_id: str = "",
        temperature: float = 0.2,
        max_tokens: int = 512,
        policy_version: str = "v1",
        use_cache: bool = True,
        allowed_models_override: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        if not model.strip():
            raise ValueError("Target model name is required")
        if not messages:
            raise ValueError("messages list cannot be empty")
        allowlist = allowed_models_override if allowed_models_override is not None else self.allowed_models
        if allowlist and model not in allowlist:
            raise GovernanceDeniedError(f"Model {model!r} is not allowlisted for project {project_id}")

        digest = hashlib.sha256(
            json.dumps(
                {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens},
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        cache_key = CacheKey(
            project_id=project_id,
            kind="llm_response",
            model_revision=model,
            policy_version=policy_version,
            input_hash=digest,
        )

        if use_cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                saved = _estimate_cost_usd(cached["prompt_tokens"], cached["completion_tokens"])
                self.store.record_llm_usage(
                    project_id=project_id,
                    consumer=consumer,
                    ref_id=ref_id,
                    model=model,
                    provider=cached["provider"],
                    prompt_tokens=0,
                    completion_tokens=0,
                    cost_usd=0.0,
                    saved_cost_usd=saved,
                    latency_ms=0.2,
                    cache_hit=True,
                )
                return {**cached, "cache_hit": True, "cost_usd": 0.0, "saved_cost_usd": saved}

        res = self.llm.complete(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
        cost_usd = _estimate_cost_usd(res.prompt_tokens, res.completion_tokens)
        out = {
            "model": res.model,
            "provider": res.provider,
            "content": res.content,
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "total_tokens": res.prompt_tokens + res.completion_tokens,
            "cost_usd": cost_usd,
            "saved_cost_usd": 0.0,
            "latency_ms": res.latency_ms,
            "cache_hit": False,
        }
        if use_cache:
            self.cache.put(cache_key, out, mutating=False)
        self.store.record_llm_usage(
            project_id=project_id,
            consumer=consumer,
            ref_id=ref_id,
            model=res.model,
            provider=res.provider,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            cost_usd=cost_usd,
            saved_cost_usd=0.0,
            latency_ms=res.latency_ms,
            cache_hit=False,
        )
        return out

    def finops_summary(self, *, project_id: int) -> dict[str, Any]:
        return self.store.finops_summary(project_id=project_id)
