"""Clause-level Policy Retriever supporting Okapi BM25, Multi-Query Merging, and optional Hybrid RRF."""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

from app.models.schemas import PolicyChunk


logger = logging.getLogger(__name__)

TOKEN_RE = re.compile(r"[a-z0-9]+")
HEADING_RE = re.compile(r"^##\s+(.+)$")
CLAUSE_RE = re.compile(r"^-\s+\*\*(\d+\.\d+)\s+([^*:]+):\*\*\s*(.+)$")

EmbedFn = Callable[[list[str]], list[list[float]]]


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class PolicyRetriever:
    """Indexes internal_bid_policy.md at clause granularity with Okapi BM25 + optional dense Hybrid RRF.

    - Default (embed_fn=None): pure-Python Okapi BM25 (k1=1.5, b=0.75) with Lucene IDF smoothing.
    - Hybrid (embed_fn provided): fuses BM25 and dense cosine rankings via Reciprocal Rank Fusion (RRF),
      batching multi-query embeddings in one call and falling back cleanly to BM25 on embedding errors.
    """

    def __init__(
        self,
        policy_path: Path | str,
        k1: float = 1.5,
        b: float = 0.75,
        embed_fn: Optional[EmbedFn] = None,
        rrf_k: int = 60,
    ) -> None:
        self.policy_path = Path(policy_path)
        self.k1 = k1
        self.b = b
        self._embed_fn = embed_fn
        self._rrf_k = rrf_k
        self.chunks: list[PolicyChunk] = []
        self._doc_texts: list[str] = []
        self._doc_tf: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._doc_embeddings: list[list[float]] = []
        self._avgdl: float = 1.0
        self._idf: dict[str, float] = {}
        self._load_and_index()

    def _load_and_index(self) -> None:
        raw = self.policy_path.read_text(encoding="utf-8")
        current_heading = "General Policy"
        parsed_chunks: list[PolicyChunk] = []

        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            heading_match = HEADING_RE.match(stripped)
            if heading_match:
                current_heading = heading_match.group(1).strip()
                continue
            clause_match = CLAUSE_RE.match(stripped)
            if clause_match:
                sec_num = clause_match.group(1).strip()
                title = clause_match.group(2).strip()
                body = clause_match.group(3).strip()
                parsed_chunks.append(
                    PolicyChunk(
                        section_id=f"Policy Section {sec_num}",
                        parent_heading=current_heading,
                        title=title,
                        content=body,
                    )
                )

        if not parsed_chunks:
            raise ValueError(f"No policy clauses parsed from '{self.policy_path}'.")

        self.chunks = parsed_chunks
        self._doc_texts = []
        self._doc_tf = []
        self._doc_lengths = []
        df: Counter[str] = Counter()

        for chunk in self.chunks:
            combined = f"{chunk.section_id} {chunk.parent_heading} {chunk.title} {chunk.content}"
            self._doc_texts.append(combined)
            tokens = _tokenize(combined)
            tf = Counter(tokens)
            self._doc_tf.append(tf)
            self._doc_lengths.append(len(tokens))
            for term in tf:
                df[term] += 1

        n_docs = len(self.chunks)
        self._avgdl = sum(self._doc_lengths) / max(n_docs, 1)
        # Non-negative Lucene BM25 IDF: ln(1 + (N - df + 0.5) / (df + 0.5))
        self._idf = {
            term: math.log(1.0 + (n_docs - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

        if self._embed_fn is not None:
            try:
                embeddings = self._embed_fn(self._doc_texts)
                if len(embeddings) == len(self.chunks):
                    self._doc_embeddings = embeddings
                else:
                    logger.warning(
                        "Embedding count mismatch (%d != %d); falling back to BM25.",
                        len(embeddings),
                        len(self.chunks),
                    )
            except Exception as exc:
                logger.warning("Policy embedding indexing failed (%s); falling back to BM25.", exc)
                self._doc_embeddings = []

    @property
    def valid_section_ids(self) -> set[str]:
        return {c.section_id for c in self.chunks}

    @property
    def retrieval_mode(self) -> str:
        return "hybrid_bm25_rrf" if self._doc_embeddings else "bm25"

    def _score_bm25(self, query: str) -> list[float]:
        q_tokens = _tokenize(query)
        if not q_tokens:
            return [0.0] * len(self.chunks)

        scores: list[float] = []
        for tf_map, dl in zip(self._doc_tf, self._doc_lengths):
            score = 0.0
            norm = 1.0 - self.b + self.b * (dl / self._avgdl)
            for term in q_tokens:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                score += idf * ((tf * (self.k1 + 1.0)) / (tf + self.k1 * norm))
            scores.append(score)
        return scores

    def _rank_query(
        self,
        query: str,
        top_k: int,
        query_vec: Optional[list[float]] = None,
    ) -> list[PolicyChunk]:
        bm25_scores = self._score_bm25(query)

        if query_vec is not None and self._doc_embeddings:
            dense_scores = [
                _cosine_similarity(query_vec, doc_vec) for doc_vec in self._doc_embeddings
            ]
            bm25_order = sorted(
                range(len(self.chunks)),
                key=lambda i: (-bm25_scores[i], self.chunks[i].section_id),
            )
            dense_order = sorted(
                range(len(self.chunks)),
                key=lambda i: (-dense_scores[i], self.chunks[i].section_id),
            )
            bm25_rank = {idx: rank for rank, idx in enumerate(bm25_order, start=1)}
            dense_rank = {idx: rank for rank, idx in enumerate(dense_order, start=1)}

            scored = [
                self.chunks[i].model_copy(
                    update={
                        "score": round(
                            (1.0 / (self._rrf_k + bm25_rank[i]) if bm25_scores[i] > 0.0 else 0.0)
                            + (1.0 / (self._rrf_k + dense_rank[i]) if dense_scores[i] > 0.0 else 0.0),
                            6,
                        )
                    }
                )
                for i in range(len(self.chunks))
            ]
        else:
            scored = [
                chunk.model_copy(update={"score": round(score, 4)})
                for chunk, score in zip(self.chunks, bm25_scores)
            ]

        scored.sort(key=lambda c: (-c.score, c.section_id))
        return scored[:top_k]

    def retrieve(self, query: str, top_k: int = 5) -> list[PolicyChunk]:
        """Return top-k policy clauses ranked by BM25 (or Hybrid BM25 + Dense RRF if embed_fn is set)."""
        query_vec: Optional[list[float]] = None
        if self._embed_fn is not None and self._doc_embeddings and query.strip():
            try:
                vecs = self._embed_fn([query])
                if vecs:
                    query_vec = vecs[0]
            except Exception as exc:
                logger.warning("Query embedding failed (%s); falling back to BM25.", exc)
        return self._rank_query(query, top_k=top_k, query_vec=query_vec)

    def retrieve_multi(
        self,
        queries: list[str],
        top_k_per_query: int = 2,
        max_results: int = 8,
    ) -> list[PolicyChunk]:
        """Run independent per-clause queries (batched embedding when hybrid) and merge top hits."""
        clean_queries = [q.strip() for q in queries if q and q.strip()]
        if not clean_queries:
            return [c.model_copy(update={"score": 0.0}) for c in self.chunks[:max_results]]

        query_vecs: list[Optional[list[float]]] = [None] * len(clean_queries)
        if self._embed_fn is not None and self._doc_embeddings:
            try:
                batched = self._embed_fn(clean_queries)
                if len(batched) == len(clean_queries):
                    query_vecs = list(batched)
                else:
                    logger.warning(
                        "Batch query embedding count mismatch (%d != %d); falling back to BM25.",
                        len(batched),
                        len(clean_queries),
                    )
            except Exception as exc:
                logger.warning("Batch query embedding failed (%s); falling back to BM25.", exc)

        best_by_section: dict[str, PolicyChunk] = {}
        for query, q_vec in zip(clean_queries, query_vecs):
            for chunk in self._rank_query(query, top_k=top_k_per_query, query_vec=q_vec):
                if chunk.score <= 0.0:
                    continue
                prev = best_by_section.get(chunk.section_id)
                if prev is None or chunk.score > prev.score:
                    best_by_section[chunk.section_id] = chunk

        if not best_by_section:
            return [c.model_copy(update={"score": 0.0}) for c in self.chunks[:max_results]]

        merged = sorted(best_by_section.values(), key=lambda c: (-c.score, c.section_id))
        return merged[:max_results]

    def get_all_chunks(self) -> list[PolicyChunk]:
        return list(self.chunks)
