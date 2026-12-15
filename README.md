# xgpu-plugin-harness

Out-of-process **XGPU Harness** integration plugin implementing Stage **H0** (`HAR01`, `HAR07`) and Stage **E7** (`HAR02`, `HAR03`, `HAR04`, `HAR06`, `HAR08`, `HAR09`, `HAR10`).

## Architectural Guarantees

- **Strict Plugin Isolation** (plugin platform rules in xgpu-backend
  `docs/architecture/plugin-platform-and-mcp.md` and `plugin-contract-v1.md`): Declares a versioned dependency on `xgpu-infra` (`>=1.0.0,<2.0.0`, `inherit_permissions: false`) and consumes infrastructure targets exclusively via the `InfraEnvironmentProvider` port — never reads Core/Infra DB tables or raw `tfstate`.
- **Swappable Runtime Engines (`HAR07`, `HAR08`, `HAR10`)**: `EngineDescriptor` + `RuntimeEnginePort`, with the adapters listed under "Implementation status".
- **Runtime AI Governance (`HAR03`)**: Allowlists models, providers, and tools; enforces token/cost/time budgets and action-specific approvals deterministically independent of LLM prompts.
- **Scoped Response & Read-Only Tool Cache (`HAR04`)**: Partitioned by `(project_id, model_revision, policy_version, key)` with TTL & invalidation; never caches side-effecting tools.
- **Digest-Pinned Admission (`SEC08`, `HAR09`)**: Every deployment and engine switch verifies `ApprovedArtifactRef` via `AdmissionVerifierPort` before start.

## Implementation status

The ports and the rules around them (governance, cache, admission checks, delegation) are real
and tested. Most adapters behind the ports are still in-process stand-ins:

| Port | Adapter | What it does today |
|---|---|---|
| `RuntimeEnginePort` | `SubprocessRuntimeEngineAdapter` | real: starts and stops an OS process (`subprocess.Popen`) |
| `RuntimeEnginePort` | `OpenClawRuntimeAdapter`, `MinimalWorkerRuntimeAdapter` | simulated: lifecycle kept in memory, placeholder artifact refs; they model the capability sets (pause/checkpoint/export vs core lifecycle only) |
| `RuntimeEnginePort` | `FakeRuntimeEngineAdapter` | test double for conformance tests |
| `InfraEnvironmentProvider` | `InMemoryInfraProvider` | in memory: not yet wired to `xgpu-infra` |
| `AdmissionVerifierPort` | `InMemoryAdmissionVerifier` | in memory: not yet wired to Core's admission gate |

The service built by `build_default_service()` (and so the published image) uses these adapters,
and the deployed plugin keeps its state in memory. Wiring the infra and admission ports to the
real services is the next step.

## Delegation (fail-closed)

- `XGPU_DELEGATION_SECRET` is **required**: the plugin refuses to start without it. It must equal `XGPU_DELEGATION_SECRET` of XGPU Core (a key used only for delegation, never Core's `SECRET_KEY`).
- `XGPU_PLUGIN_INSECURE_DEV_MODE=true` skips token verification for local development only; it is ignored when `XGPU_ENV=production`.

## Running as a container

Every release publishes `ghcr.io/tbs093a/xgpu-plugin-harness:<version>` (and `:latest`). The service
listens on port 8000. Environment:

- `XGPU_DELEGATION_SECRET`: the backend's delegation key (required).

```bash
docker run -d -p 8000:8000 -e XGPU_DELEGATION_SECRET=... ghcr.io/tbs093a/xgpu-plugin-harness:latest
```

Then install it in xgpu: Plugins -> Available on GitHub -> Install, with the service URL the
backend reaches (in docker compose: `http://xgpu-plugin-harness:8000`).
