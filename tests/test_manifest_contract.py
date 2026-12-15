"""plugin.manifest.json against the plugin's own handlers and against Core's contract code (PLG01).

``XGPU_CORE_SRC`` points at xgpu-backend's ``application_v2`` (CI checks out its ``develop``): the
manifest is then parsed and validated by Core's ``xgpu.plugins`` exactly as installing it would,
including the core API range and the ``ui`` block. Without it that test is skipped locally; in CI
``XGPU_REQUIRE_CORE_CONTRACT=1`` turns the skip into a failure.

Same pattern as xgpu-plugin-infra ``tests/test_manifest_contract.py``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from xgpu_harness.app import MANIFEST_PATH, create_app


def _manifest() -> dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _ui_operation_refs(node: Any) -> set[str]:
    refs: set[str] = set()
    if isinstance(node, dict):
        props = node.get("props") or {}
        if isinstance(props.get("operation"), str):
            refs.add(props["operation"])
        for key in ("actions", "row_actions", "operations"):
            for entry in props.get(key) or ():
                refs.add(entry if isinstance(entry, str) else entry.get("operation"))
        for value in node.values():
            refs |= _ui_operation_refs(value)
    elif isinstance(node, list):
        for item in node:
            refs |= _ui_operation_refs(item)
    return refs - {None}


def test_every_declared_operation_has_a_handler():
    client = TestClient(create_app(_defer_startup_check=True))
    unhandled = []
    for op in _manifest()["operations"]:
        resp = client.post("/operations/execute", json={"operation_name": op["name"], "input": {}})
        # empty input makes a real handler fail on a missing field; only the fallthrough says this
        if resp.status_code == 404 and "Unsupported operation" in resp.text:
            unhandled.append(op["name"])
    assert unhandled == []


def test_the_dashboard_only_names_operations_the_manifest_declares():
    manifest = _manifest()
    declared = {op["name"] for op in manifest["operations"]}
    assert _ui_operation_refs(manifest.get("ui") or {}) <= declared


def test_package_and_manifest_versions_match():
    import tomllib

    pyproject = tomllib.loads((MANIFEST_PATH.parent / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == _manifest()["version"]


def _core_src() -> Path | None:
    raw = os.getenv("XGPU_CORE_SRC", "").strip()
    if raw:
        return Path(raw)
    if os.getenv("XGPU_REQUIRE_CORE_CONTRACT") == "1":
        pytest.fail("XGPU_REQUIRE_CORE_CONTRACT=1 but XGPU_CORE_SRC is not set")
    return None


def test_core_accepts_the_manifest():
    src = _core_src()
    if src is None:
        pytest.skip("XGPU_CORE_SRC not set: Core's contract code is not available")
    sys.path.insert(0, str(src))
    try:
        from xgpu.plugins.contract import CORE_API_VERSION
        from xgpu.plugins.validation import load_manifest_file, validate_manifest
    finally:
        sys.path.remove(str(src))

    manifest = load_manifest_file(MANIFEST_PATH)  # raises PluginContractError on any schema violation
    issues = validate_manifest(manifest, core_api_version=CORE_API_VERSION)
    assert issues == [], [str(issue) for issue in issues]
    if manifest.ui is not None:
        assert manifest.ui.operation_refs() <= {op.name for op in manifest.operations}
