# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- **release:** keep ghcr.io login active for SLSA OCI provenance attestation (#27)

### Security
- **security:** add SECURITY.md, CODEOWNERS, Dependabot, and SLSA/Cosign release attestations (#21)

### Other
- **license:** relicense to GNU AGPL-3.0 (#20)

## [v0.8.1] - 2026-12-30

### Fixed
- **harness:** atomic single-executor mission claim + real Git clone, allowlisted verifier, parallel DAG & plan gate (#19)

## [v0.8.0] - 2026-12-30

### Added
- **harness:** per-mission isolated RAG & Scion sandbox, smart model tiering, async swarm & auto-repair (#18)

## [v0.7.1] - 2026-12-30

### Fixed
- **harness:** accept virtual kb_id='rag.local' when creating multi-agent missions (#17)

## [v0.7.0] - 2026-12-30

### Added
- **harness:** integrate rag.local SQLite FTS5 adapter, Scion v0.3 RuntimeEnginePort & Core PLG03 proxy (#16)

## [v0.6.0] - 2026-12-30

### Added
- **harness:** multi-agent swarm missions on xgpu-infra, built-in RAG (PLG03), Core LLM router & FinOps (#15)

## [v0.5.1] - 2026-12-17

### Other
- Merge pull request #12 from TBS093A/chore/ai-workflow
- **ci:** take the gate scripts from TBS093A/xgpu-ci (d0849f63) (#13)
- **ai:** let the reviewer navigate with rag-local
- manifest contract against Core develop, coverage floor; CLAUDE.md and reviewer

## [v0.5.0] - 2026-12-11

### Added
- **ui:** dashboard section in dark

### Other
- Merge pull request #11 from TBS093A/feat/dashboard-section

## [v0.4.0] - 2026-12-11

### Added
- **image:** container image, built and smoke-tested in pre-merge, published on release

### Other
- Merge pull request #10 from TBS093A/feat/container-image

## [v0.3.2] - 2026-12-11

### Fixed
- **security:** fail closed without XGPU_DELEGATION_SECRET; insecure dev mode only explicitly

### Other
- Merge pull request #9 from TBS093A/fix/delegation-fail-closed

## [v0.3.1] - 2026-12-11

### Fixed
- **security:** defer default app startup check to ASGI lifespan so explicit secret injection works (#8)

## [v0.3.0] - 2026-12-11

### Added
- **security:** require XGPU_DELEGATION_SECRET at startup in production (#7)

## [v0.2.1] - 2026-12-11

### Other
- **pre-merge:** upload merged gate-results.json artifact for async agent callbacks (#6)

## [v0.2.0] - 2026-12-11

### Added
- **harness:** add receiver-side Core delegation verification and real SubprocessRuntimeEngineAdapter

### Other
- Merge pull request #5 from TBS093A/feat/delegation-and-subprocess-runtime

## [v0.1.1] - 2026-12-11

### Other
- Merge pull request #4 from TBS093A/chore/rename-to-xgpu-plugin-harness
- align package metadata, workflows and docs with TBS093A/xgpu-plugin-harness

## [v0.1.0] - 2026-12-11

### Added
- **evals:** implement HAR05 bot evaluations, regression gates and provenance-preserving rollback
- **harness:** implement xgpu-harness plugin, swappable EngineDescriptor/RuntimeEnginePort, governance, cache & conformance suite (H0, E7)

### Other
- Merge pull request #3 from TBS093A/chore/standardize-ci-and-gplv3
- **ci:** standardize pre-merge/post-merge/release gates and add GNU GPLv3 LICENSE
- Merge pull request #2 from TBS093A/feat/t2-har05-evals-promotion
- Merge pull request #1 from TBS093A/feat/h0-e7-harness-plugin-conformance
- initialize xgpu-harness repository
