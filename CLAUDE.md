# xgpu-plugin-harness

An out-of-process plugin of the xgpu platform (Core is `TBS093A/xgpu-backend`). It deploys and
governs agent "bots" on runtime engines that can be swapped. Core calls it over the plugin
contract: `POST /operations/execute` with a delegation token, plus `GET /manifest` and
`GET /health`. What the plugin offers is declared in `plugin.manifest.json`. See README
"Implementation status" for what is real and what is still an in-memory stand-in.

## Layout

- `xgpu_harness/domain.py`: value objects (`EngineDescriptor`, `ApprovedArtifactRef`, deployments)
- `xgpu_harness/ports.py`: ports (`InfraEnvironmentProvider`, `AdmissionVerifierPort`,
  `RuntimeEnginePort`, `CacheProviderPort`) and their in-memory adapters
- `xgpu_harness/engines.py`: `EngineCatalog` and the runtime engine adapters
- `xgpu_harness/governance.py`: model/tool allowlists, budgets and approvals (HAR03)
- `xgpu_harness/service.py`: `HarnessService`, the use cases behind each operation
- `xgpu_harness/evals.py`: eval scenarios, baseline comparison and promotion blocking (HAR05)
- `xgpu_harness/delegation.py`: delegation token verification (fail-closed)
- `xgpu_harness/app.py`: FastAPI. It maps manifest operations to service calls and service errors
  to HTTP, and nothing else.

## Rules

1. **Fail closed.** The plugin starts only with `XGPU_DELEGATION_SECRET`. Every operation verifies
   the delegation token: audience is the plugin id, the project matches, and the token carries the
   scopes the manifest declares for that operation. `XGPU_PLUGIN_INSECURE_DEV_MODE` is for local
   development only and is ignored in production. Never add a code path that skips these checks.
2. **No access to Core or Infra data.** Never touch their databases, `tfstate` or internal
   endpoints. Infrastructure is reached only through `InfraEnvironmentProvider`, admission only
   through `AdmissionVerifierPort`.
3. **Manifest and code move together.**
   - Every operation in `plugin.manifest.json` has exactly one handler in `app.py`.
   - Every operation the `ui` block names is declared.
   - `version` in the manifest equals `version` in `pyproject.toml`.
   - The manifest is accepted by Core `develop`.
   `tests/test_manifest_contract.py` checks all four. Changing an operation's input or scopes is a
   contract change: bump the version (minor for additions, major for breaking changes).
4. **Hexagonal.** Use cases live in `service.py` and depend on ports, never on FastAPI or a
   concrete adapter. A new engine is a new adapter that `EngineCatalog` registers, with no
   `if engine_id == ...` in the service. Capabilities an engine lacks are rejected before
   execution, with no side effects (`UnsupportedCapabilityError`).
5. **Honest docs.** An adapter that only simulates must say so in its docstring and in the README
   status table.
6. **Tests with every change.** They run without Core: `conftest.py` enables the insecure dev mode,
   and delegation tests turn it off themselves.

## Commands

```bash
pip install -e ".[dev]"
pytest                                          # whole suite
pytest --cov=xgpu_harness --cov-report=term     # CI fails below COVERAGE_MIN (pre-merge.yml)
ruff check xgpu_harness tests
# the manifest as Core develop validates it (CI: manifest-contract job)
XGPU_CORE_SRC=../xgpu-backend/application_v2 pytest tests/test_manifest_contract.py
```

## Workflow

- `ci-gate.py`, `build-pr-comment.py` and `ci-shared.py` come from
  [TBS093A/xgpu-ci](https://github.com/TBS093A/xgpu-ci), pinned in `.github/ci-shared.lock`.
  Never edit them here: the `shared-ci` check fails on that. Change them in xgpu-ci, then run
  `python3 ci-shared.py update <commit>`. This repository's rows of the PR comment table are in
  `.github/ci-gates.json`.
- Branch from `develop` (`feat/…`, `fix/…`, `chore/…`). PRs target `develop`, and commits follow
  Conventional Commits with a scope.
- `pre-merge` is the gate. It runs gitleaks, Trivy fs, ruff, pytest with a coverage floor, the
  manifest contract against Core `develop`, and an image build with a smoke test. `release`
  publishes `ghcr.io/tbs093a/xgpu-plugin-harness:<version>`.
- The PR description says what changed and why it was done this way.
- Core's CI validates the manifest of this repo's **latest release** (xgpu-backend,
  `plugin-manifests` job). A release that Core no longer accepts fails Core's PRs.
