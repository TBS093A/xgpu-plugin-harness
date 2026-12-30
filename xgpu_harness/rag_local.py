"""Read-only adapter querying a `rag.local` SQLite FTS5 + AST code-graph database (`XGPU_RAG_LOCAL_DB`).

Connects directly to the user's existing `rag.local` index (`chunks`, `chunks_fts`, `symbols`, `edges`)
using Python's stdlib sqlite3 with zero extra dependencies, returning AST-chunked code/doc hits
compatible with `harness.kb_query` and PLG03 `harness.rag.query`.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

_WORD_RE = re.compile(r"[A-Za-z0-9_.-]{2,}")


def _fts_query(raw: str) -> str:
    tokens = _WORD_RE.findall(raw or "")
    if not tokens:
        return ""
    return " OR ".join(f'"{t.replace(chr(34), "")}"' for t in tokens[:12])


class RagLocalSqliteAdapter:
    """Queries an existing `rag.local` SQLite index (FTS5 BM25 over AST chunks + code symbols)."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

    def available(self) -> bool:
        return self.db_path.is_file()

    def search(self, *, query: str, top_k: int = 5, project: str | None = None) -> list[dict[str, Any]]:
        fts = _fts_query(query)
        if not fts or not self.available():
            return []
        limit = max(1, min(int(top_k), 25))
        uri = f"file:{self.db_path}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            sql = """
                SELECT c.project, c.path, c.start_line, c.end_line, c.symbol, c.content,
                       (-bm25(chunks_fts, 1.0, 2.0, 5.0, 1.0)) AS score
                FROM chunks_fts
                JOIN chunks c ON c.id = chunks_fts.rowid
                WHERE chunks_fts MATCH ?
            """
            params: list[Any] = [fts]
            if project:
                sql += " AND c.project = ?"
                params.append(project)
            sql += " ORDER BY score DESC LIMIT ?"
            params.append(limit)
            rows = conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return []
        finally:
            conn.close()

        return [
            {
                "kb_id": "rag.local",
                "doc_id": f"{r['project']}/{r['path']}",
                "title": f"{r['project']}/{r['path']}:{r['start_line']}-{r['end_line']}"
                + (f" [{r['symbol']}]" if r["symbol"] else ""),
                "chunk_index": int(r["start_line"] or 0),
                "score": round(float(r["score"] or 0.0), 4),
                "text": str(r["content"] or "")[:1200],
                "metadata": {
                    "source": "rag.local",
                    "project": r["project"],
                    "path": r["path"],
                    "symbol": r["symbol"] or "",
                    "start_line": int(r["start_line"] or 0),
                    "end_line": int(r["end_line"] or 0),
                },
            }
            for r in rows
        ]
