"""Built-in project-scoped RAG / Knowledge Bases exported as PLG03 capability `harness.rag.query`."""

from __future__ import annotations

import json
import math
import re
import uuid
from collections import Counter
from typing import Any

from xgpu_harness.rag_local import RagLocalSqliteAdapter
from xgpu_harness.store import HarnessStore

_TOKEN_RE = re.compile(r"[a-z0-9_.-]{2,}")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _chunk_text(text: str, *, chunk_size: int = 600, chunk_overlap: int = 80) -> list[str]:
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    words = cleaned.split()
    if not words:
        return []
    step = max(20, chunk_size - max(0, min(chunk_overlap, chunk_size // 2)))
    chunks: list[str] = []
    pos = 0
    while pos < len(words):
        segment = " ".join(words[pos : pos + chunk_size]).strip()
        if segment:
            chunks.append(segment)
        if pos + chunk_size >= len(words):
            break
        pos += step
    return chunks


class KnowledgeBaseService:
    """Project-isolated RAG Knowledge Base with deterministic chunking & BM25 retrieval.

    Reused cross-module by xgpu-plugin-artex via PLG03 `harness.rag.query` (zero code duplication).
    """

    def __init__(self, store: HarnessStore, *, rag_local: RagLocalSqliteAdapter | None = None) -> None:
        self.store = store
        self.rag_local = rag_local

    def create_kb(
        self,
        *,
        project_id: int,
        name: str,
        kb_id: str | None = None,
        description: str = "",
        chunk_size: int = 600,
        chunk_overlap: int = 80,
    ) -> dict[str, Any]:
        if not name.strip():
            raise ValueError("Knowledge base name is required")
        resolved_id = (kb_id or "").strip() or f"kb-{uuid.uuid4().hex[:10]}"
        return self.store.create_kb(
            kb_id=resolved_id,
            project_id=project_id,
            name=name.strip(),
            description=description.strip(),
            chunk_size=max(50, int(chunk_size)),
            chunk_overlap=max(0, int(chunk_overlap)),
        )

    def list_kbs(self, *, project_id: int) -> list[dict[str, Any]]:
        return self.store.list_kbs(project_id=project_id)

    def ingest_document(
        self,
        *,
        project_id: int,
        kb_id: str,
        title: str,
        content: str,
        doc_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        kb = self.store.get_kb(kb_id=kb_id, project_id=project_id)
        resolved_doc = (doc_id or "").strip() or f"doc-{uuid.uuid4().hex[:10]}"
        segments = _chunk_text(content, chunk_size=int(kb["chunk_size"]), chunk_overlap=int(kb["chunk_overlap"]))
        if not segments:
            raise ValueError("Document content cannot be empty")
        meta = dict(metadata or {})
        rows = [(f"{resolved_doc}#{idx}", idx, seg, meta) for idx, seg in enumerate(segments)]
        stored = self.store.replace_doc_chunks(
            kb_id=kb_id,
            project_id=project_id,
            doc_id=resolved_doc,
            title=title.strip() or resolved_doc,
            chunks=rows,
        )
        return {
            "kb_id": kb_id,
            "project_id": project_id,
            "doc_id": resolved_doc,
            "title": title.strip() or resolved_doc,
            "chunks_indexed": stored,
        }

    def query(
        self,
        *,
        project_id: int,
        query: str,
        kb_id: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        q_tokens = _tokenize(query)
        if not q_tokens:
            raise ValueError("Query text cannot be empty")
        limit = max(1, min(int(top_k), 25))
        if kb_id == "rag.local":
            hits = self.rag_local.search(query=query, top_k=limit) if self.rag_local else []
            return {"project_id": project_id, "kb_id": "rag.local", "query": query, "hits": hits}
        if kb_id:
            self.store.get_kb(kb_id=kb_id, project_id=project_id)
        chunks = self.store.fetch_chunks(project_id=project_id, kb_id=kb_id)
        local_hits = self.rag_local.search(query=query, top_k=limit) if (kb_id is None and self.rag_local) else []
        if not chunks:
            return {"project_id": project_id, "kb_id": kb_id, "query": query, "hits": local_hits[:limit]}

        doc_tokens = [_tokenize(f"{c['title']} {c['content']}") for c in chunks]
        n_docs = len(doc_tokens)
        avg_len = sum(len(toks) for toks in doc_tokens) / max(1, n_docs)

        df: Counter[str] = Counter()
        for toks in doc_tokens:
            for term in set(toks):
                df[term] += 1

        k1, b = 1.5, 0.75
        scored: list[tuple[float, dict[str, Any]]] = []
        for chunk, toks in zip(chunks, doc_tokens, strict=True):
            tf = Counter(toks)
            doc_len = len(toks) or 1
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * ((freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * (doc_len / avg_len))))
            if score > 0.0:
                scored.append((score, chunk))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        hits = [
            {
                "kb_id": c["kb_id"],
                "doc_id": c["doc_id"],
                "title": c["title"],
                "chunk_index": c["chunk_index"],
                "score": round(score, 4),
                "text": c["content"],
                "metadata": json.loads(c["metadata_json"] or "{}"),
            }
            for score, c in scored[:limit]
        ]
        if local_hits:
            hits = sorted(hits + local_hits, key=lambda h: h["score"], reverse=True)[:limit]
        return {"project_id": project_id, "kb_id": kb_id, "query": query, "hits": hits}
