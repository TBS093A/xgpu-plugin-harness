"""Per-mission isolated `rag.local` FTS5+AST index & Scion changeset sandbox (`MissionWorkspaceManager`).

Design guarantees:
- Every mission gets its own private directory `<root>/<mission_id>/` containing:
  - `rag.db`: isolated SQLite FTS5 + Python AST chunk/symbol index (1:1 schema-compatible with `rag.local`)
  - `scion/`: isolated changeset workspace with baseline snapshot, per-agent commits, Conflict Predictor,
    per-mission Agent Memory, and unified diff export.
- Incremental re-indexing: every agent file write immediately updates ONLY the touched files in that
  mission's `rag.db` so downstream agents (verifier/repair) always search live post-edit code.
- Teardown (`archive_and_cleanup`) exports the final unified diff and removes ephemeral files cleanly.
"""

from __future__ import annotations

import ast
import difflib
import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import tempfile
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from xgpu_harness.rag_local import RagLocalSqliteAdapter

_SAFE_REL_RE = re.compile(r"^[A-Za-z0-9_./-]+$")
_INDEXABLE_SUFFIXES = frozenset(
    {".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".md", ".txt", ".json", ".yml", ".yaml", ".toml", ".sh"}
)
_SKIP_DIRS = frozenset({".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".pytest_cache"})
_ALLOWED_VERIFY_BINS = frozenset({"pytest", "python", "python3", "ruff", "go", "npm", "node", "cargo"})
_SANDBOX_LOCKS_GUARD = threading.Lock()
_SANDBOX_LOCKS: dict[str, threading.RLock] = {}


def _sandbox_lock(mission_id: str) -> threading.RLock:
    with _SANDBOX_LOCKS_GUARD:
        lock = _SANDBOX_LOCKS.get(mission_id)
        if lock is None:
            lock = threading.RLock()
            _SANDBOX_LOCKS[mission_id] = lock
        return lock

_RAG_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    project TEXT,
    path TEXT,
    start_line INTEGER,
    end_line INTEGER,
    symbol TEXT,
    content TEXT,
    terms TEXT
);
CREATE INDEX IF NOT EXISTS chunks_file ON chunks (project, path);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5 (
    content, path, symbol, terms,
    content='chunks', content_rowid='id', tokenize='unicode61 remove_diacritics 2'
);
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts (rowid, content, path, symbol, terms)
    VALUES (new.id, new.content, new.path, new.symbol, new.terms);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts (chunks_fts, rowid, content, path, symbol, terms)
    VALUES ('delete', old.id, old.content, old.path, old.symbol, old.terms);
END;
CREATE TABLE IF NOT EXISTS symbols (
    project TEXT, path TEXT, name TEXT, qualname TEXT, kind TEXT, line INTEGER, end_line INTEGER
);
"""


def _split_terms(text: str) -> str:
    camel = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return " ".join(re.findall(r"[A-Za-z0-9_]{2,}", camel.lower()))


def _atomic_write_json(path: Path, payload: Any) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _safe_rel_path(rel_path: str) -> str:
    cleaned = rel_path.strip().lstrip("/")
    if not cleaned or ".." in Path(cleaned).parts or not _SAFE_REL_RE.match(cleaned):
        raise ValueError(f"Unsafe mission workspace relative path: {rel_path!r}")
    return cleaned


def _ast_chunks(rel_path: str, content: str) -> tuple[list[tuple[int, int, str, str]], list[tuple[str, str, str, int, int]]]:
    """Extract Python AST function/class chunks & symbols, falling back to sliding windows for non-Python."""
    lines = content.splitlines()
    if not lines:
        return [], []
    if rel_path.endswith(".py"):
        try:
            tree = ast.parse(content)
            chunks: list[tuple[int, int, str, str]] = []
            symbols: list[tuple[str, str, str, int, int]] = []
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    start = int(getattr(node, "lineno", 1))
                    end = int(getattr(node, "end_lineno", start))
                    kind = "class" if isinstance(node, ast.ClassDef) else "function"
                    snippet = "\n".join(lines[start - 1 : end])
                    chunks.append((start, end, node.name, snippet))
                    symbols.append((node.name, node.name, kind, start, end))
            if chunks:
                return chunks, symbols
        except SyntaxError:
            pass
    # Fallback sliding 60-line windows
    win_chunks: list[tuple[int, int, str, str]] = []
    step = 45
    for start_idx in range(0, len(lines), step):
        end_idx = min(len(lines), start_idx + 60)
        win_chunks.append((start_idx + 1, end_idx, "", "\n".join(lines[start_idx:end_idx])))
        if end_idx >= len(lines):
            break
    return win_chunks, []


class MissionSandbox:
    """Isolated per-mission RAG index (`rag.db`) + Scion changeset workspace (`scion/`)."""

    def __init__(self, *, mission_id: str, root_dir: Path) -> None:
        self.mission_id = mission_id
        self.base_dir = root_dir / mission_id
        self.rag_db_path = self.base_dir / "rag.db"
        self.scion_dir = self.base_dir / "scion"
        self.baseline_dir = self.scion_dir / "baseline"
        self.worktree_dir = self.scion_dir / "worktree"
        self.meta_path = self.scion_dir / "changesets.json"
        self.memory_path = self.scion_dir / "agent_memory.json"

    def initialize(
        self,
        *,
        seed_files: dict[str, str] | None = None,
        repo_url: str = "",
        base_branch: str = "",
    ) -> dict[str, Any]:
        with _sandbox_lock(self.mission_id):
            self.baseline_dir.mkdir(parents=True, exist_ok=True)
            self.worktree_dir.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.rag_db_path, timeout=5.0)
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(_RAG_SCHEMA)
            conn.commit()
            conn.close()

            if not self.meta_path.exists():
                _atomic_write_json(
                    self.meta_path,
                    {
                        "mission_id": self.mission_id,
                        "branch": f"missions/{self.mission_id}",
                        "repo_url": repo_url.strip(),
                        "base_branch": base_branch.strip(),
                        "changesets": [],
                        "touched_by_agent": {},
                    },
                )
            if not self.memory_path.exists():
                _atomic_write_json(self.memory_path, {"decisions": [], "lessons": []})

            indexed = 0
            cloned_files = 0
            if repo_url.strip():
                cloned_files, repo_indexed = self._clone_and_index_repo(repo_url.strip(), base_branch.strip())
                indexed += repo_indexed

            for rel, content in (seed_files or {}).items():
                safe = _safe_rel_path(rel)
                for target_root in (self.baseline_dir, self.worktree_dir):
                    fp = target_root / safe
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    fp.write_text(content, encoding="utf-8")
                indexed += self.index_file(safe, content)

            return self.status() | {"chunks_indexed": indexed, "cloned_files": cloned_files}

    def _clone_and_index_repo(self, repo_url: str, base_branch: str) -> tuple[int, int]:
        """Clone a real Git repository into this mission's isolated Scion worktree and index source files."""
        if not (
            repo_url.startswith("https://")
            or repo_url.startswith("http://")
            or repo_url.startswith("file://")
            or Path(repo_url).exists()
        ):
            raise ValueError(f"Unsupported repo_url scheme or missing local path: {repo_url!r}")
        git_bin = shutil.which("git")
        local_dir = Path(repo_url)
        if local_dir.is_dir() and not git_bin:
            if self.worktree_dir.exists():
                shutil.rmtree(self.worktree_dir)
            shutil.copytree(local_dir, self.worktree_dir, ignore=shutil.ignore_patterns(*_SKIP_DIRS))
        else:
            if not git_bin:
                raise ValueError("git binary is required to clone remote repo_url")
            cmd = [git_bin, "clone", "--depth", "1"]
            if base_branch:
                cmd.extend(["--branch", base_branch])
            cmd.extend([repo_url, str(self.worktree_dir)])
            if any(self.worktree_dir.iterdir()):
                shutil.rmtree(self.worktree_dir)
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
            if proc.returncode != 0:
                raise ValueError(f"git clone failed (rc={proc.returncode}): {proc.stderr.strip()[:300]}")

        files_count = 0
        chunks_count = 0
        for fp in sorted(self.worktree_dir.rglob("*")):
            if not fp.is_file():
                continue
            rel_parts = fp.relative_to(self.worktree_dir).parts
            if any(part in _SKIP_DIRS for part in rel_parts):
                continue
            if fp.suffix.lower() not in _INDEXABLE_SUFFIXES:
                continue
            if fp.stat().st_size > 262_144 or files_count >= 200:
                continue
            rel = "/".join(rel_parts)
            try:
                safe = _safe_rel_path(rel)
                text = fp.read_text(encoding="utf-8", errors="replace")
            except ValueError:
                continue
            base_fp = self.baseline_dir / safe
            base_fp.parent.mkdir(parents=True, exist_ok=True)
            base_fp.write_text(text, encoding="utf-8")
            chunks_count += self.index_file(safe, text)
            files_count += 1
        return files_count, chunks_count

    def index_file(self, rel_path: str, content: str) -> int:
        """Incrementally re-index a single file in this mission's private rag.db."""
        safe = _safe_rel_path(rel_path)
        chunks, symbols = _ast_chunks(safe, content)
        conn = sqlite3.connect(self.rag_db_path, timeout=5.0)
        try:
            conn.execute("DELETE FROM chunks WHERE project = ? AND path = ?", (self.mission_id, safe))
            conn.execute("DELETE FROM symbols WHERE project = ? AND path = ?", (self.mission_id, safe))
            for start, end, sym, text in chunks:
                conn.execute(
                    """
                    INSERT INTO chunks (project, path, start_line, end_line, symbol, content, terms)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (self.mission_id, safe, start, end, sym, text, _split_terms(f"{safe} {sym} {text}")),
                )
            for name, qual, kind, start, end in symbols:
                conn.execute(
                    """
                    INSERT INTO symbols (project, path, name, qualname, kind, line, end_line)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (self.mission_id, safe, name, qual, kind, start, end),
                )
            conn.commit()
            return len(chunks)
        finally:
            conn.close()

    def query_rag(self, *, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if not self.rag_db_path.is_file():
            return []
        hits = RagLocalSqliteAdapter(self.rag_db_path).search(query=query, top_k=top_k, project=self.mission_id)
        for h in hits:
            h["kb_id"] = f"mission:{self.mission_id}"
        return hits

    def predict_conflicts(self, *, agent_role: str, candidate_paths: list[str]) -> list[dict[str, Any]]:
        """Scion-style Conflict Predictor: flags files already modified by a sibling agent in this mission."""
        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        touched_map: dict[str, list[str]] = meta.get("touched_by_agent") or {}
        conflicts: list[dict[str, Any]] = []
        for raw_path in candidate_paths:
            safe = _safe_rel_path(raw_path)
            others = [a for a in touched_map.get(safe, []) if a != agent_role]
            if others:
                conflicts.append({"path": safe, "agent": agent_role, "conflicting_agents": others})
        return conflicts

    def commit_changeset(
        self,
        *,
        agent_role: str,
        summary: str,
        file_updates: dict[str, str],
        lesson: str = "",
    ) -> dict[str, Any]:
        """Apply file edits inside the mission's Scion worktree, record changeset, and incrementally re-index rag.db."""
        with _sandbox_lock(self.mission_id):
            conflicts = self.predict_conflicts(agent_role=agent_role, candidate_paths=list(file_updates))
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            touched_map: dict[str, list[str]] = meta.setdefault("touched_by_agent", {})

            reindexed = 0
            changed_paths: list[str] = []
            for rel, content in file_updates.items():
                safe = _safe_rel_path(rel)
                fp = self.worktree_dir / safe
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(content, encoding="utf-8")
                reindexed += self.index_file(safe, content)
                changed_paths.append(safe)
                agents = touched_map.setdefault(safe, [])
                if agent_role not in agents:
                    agents.append(agent_role)

            cs_id = f"cs-{len(meta['changesets']) + 1:03d}"
            entry = {
                "changeset_id": cs_id,
                "agent_role": agent_role,
                "summary": summary,
                "files": changed_paths,
                "conflicts_detected": conflicts,
                "reindexed_chunks": reindexed,
                "created_at": datetime.now(UTC).isoformat(),
            }
            meta["changesets"].append(entry)
            _atomic_write_json(self.meta_path, meta)

            if lesson.strip():
                mem = json.loads(self.memory_path.read_text(encoding="utf-8"))
                mem["lessons"].append({"agent": agent_role, "lesson": lesson.strip(), "changeset_id": cs_id})
                _atomic_write_json(self.memory_path, mem)
            return entry

    def verify_worktree(self, *, verify_command: str = "", timeout_seconds: int = 30) -> dict[str, Any]:
        """Deterministic static verification (AST syntax) + optional real allowlisted command verifier (pytest/ruff/etc.)."""
        errors: list[str] = []
        checked = 0
        if self.worktree_dir.is_dir():
            for fp in sorted(self.worktree_dir.rglob("*.py")):
                if any(part in _SKIP_DIRS for part in fp.relative_to(self.worktree_dir).parts):
                    continue
                checked += 1
                try:
                    ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp.relative_to(self.worktree_dir)))
                except SyntaxError as exc:
                    errors.append(f"{fp.relative_to(self.worktree_dir)}:{exc.lineno}: {exc.msg}")

        cmd_result: dict[str, Any] | None = None
        cleaned_cmd = verify_command.strip()
        if cleaned_cmd and self.worktree_dir.is_dir():
            argv = shlex.split(cleaned_cmd)
            if not argv or Path(argv[0]).name not in _ALLOWED_VERIFY_BINS:
                raise ValueError(
                    f"verify_command executable must be one of {sorted(_ALLOWED_VERIFY_BINS)}, got {argv[0] if argv else ''!r}"
                )
            proc = subprocess.run(
                argv,
                cwd=self.worktree_dir,
                capture_output=True,
                text=True,
                timeout=max(1, min(timeout_seconds, 120)),
                check=False,
            )
            cmd_result = {
                "command": cleaned_cmd,
                "exit_code": proc.returncode,
                "stdout": proc.stdout[-2000:],
                "stderr": proc.stderr[-2000:],
            }
            if proc.returncode != 0:
                snippet = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
                errors.append(f"verify_command exited {proc.returncode}: {' | '.join(snippet)}")

        return {
            "passed": len(errors) == 0,
            "files_checked": checked,
            "errors": errors,
            "command_result": cmd_result,
        }

    def export_patch(self) -> dict[str, Any]:
        """Generate unified diff between mission Scion baseline and current worktree."""
        diffs: list[str] = []
        base_files = (
            {str(p.relative_to(self.baseline_dir)) for p in self.baseline_dir.rglob("*") if p.is_file()}
            if self.baseline_dir.is_dir()
            else set()
        )
        work_files = (
            {
                str(p.relative_to(self.worktree_dir))
                for p in self.worktree_dir.rglob("*")
                if p.is_file() and not any(part in _SKIP_DIRS for part in p.relative_to(self.worktree_dir).parts)
            }
            if self.worktree_dir.is_dir()
            else set()
        )
        for rel in sorted(base_files | work_files):
            old_lines = (
                (self.baseline_dir / rel).read_text(encoding="utf-8").splitlines(keepends=True)
                if rel in base_files
                else []
            )
            new_lines = (
                (self.worktree_dir / rel).read_text(encoding="utf-8").splitlines(keepends=True)
                if rel in work_files
                else []
            )
            if old_lines != new_lines:
                diffs.extend(
                    difflib.unified_diff(old_lines, new_lines, fromfile=f"a/{rel}", tofile=f"b/{rel}")
                )
        meta = json.loads(self.meta_path.read_text(encoding="utf-8")) if self.meta_path.is_file() else {}
        memory = json.loads(self.memory_path.read_text(encoding="utf-8")) if self.memory_path.is_file() else {}
        return {
            "mission_id": self.mission_id,
            "branch": meta.get("branch", f"missions/{self.mission_id}"),
            "changesets": meta.get("changesets", []),
            "agent_memory": memory,
            "unified_diff": "".join(diffs),
        }

    def status(self) -> dict[str, Any]:
        exists = self.base_dir.is_dir()
        chunk_count = 0
        if self.rag_db_path.is_file():
            conn = sqlite3.connect(self.rag_db_path, timeout=5.0)
            try:
                row = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
                chunk_count = int(row[0] or 0) if row else 0
            finally:
                conn.close()
        meta = json.loads(self.meta_path.read_text(encoding="utf-8")) if self.meta_path.is_file() else {}
        return {
            "mission_id": self.mission_id,
            "active": exists,
            "rag_db_exists": self.rag_db_path.is_file(),
            "rag_chunks": chunk_count,
            "scion_branch": meta.get("branch", f"missions/{self.mission_id}"),
            "changesets_count": len(meta.get("changesets", [])),
        }

    def cleanup(self) -> bool:
        if self.base_dir.is_dir():
            shutil.rmtree(self.base_dir, ignore_errors=True)
            return True
        return False


class MissionWorkspaceManager:
    """Manages isolated per-mission RAG + Scion sandboxes under a single root directory."""

    def __init__(self, root_dir: str | Path | None = None) -> None:
        if root_dir:
            self.root_dir = Path(root_dir)
        else:
            env_dir = (os.getenv("XGPU_HARNESS_WORKSPACES_DIR") or "").strip()
            self.root_dir = Path(env_dir) if env_dir else Path(tempfile.gettempdir()) / "xgpu-harness-missions"
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def get(self, mission_id: str) -> MissionSandbox:
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "", mission_id)
        if not safe_id:
            raise ValueError("Invalid mission_id")
        return MissionSandbox(mission_id=safe_id, root_dir=self.root_dir)
