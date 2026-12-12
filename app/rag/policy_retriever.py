"""Section-aware Okapi BM25 Policy Retriever for internal_bid_policy.md (RAG)."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

from app.models.schemas import PolicyChunk


TOKEN_RE = re.compile(r"[a-z0-9]+")
HEADING_RE = re.compile(r"^##\s+(.+)$")
CLAUSE_RE = re.compile(r"^-\s+\*\*(\d+\.\d+)\s+([^*:]+):\*\*\s*(.+)$")


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class PolicyRetriever:
    """Indexes internal_bid_policy.md at clause granularity and ranks clauses via Okapi BM25.

    Uses standard Okapi BM25 (k1=1.5, b=0.75) with non-negative Lucene IDF smoothing
    so small policy corpora never produce negative term weights.
    """

    def __init__(
        self,
        policy_path: Path | str,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.policy_path = Path(policy_path)
        self.k1 = k1
        self.b = b
        self.chunks: list[PolicyChunk] = []
        self._doc_tf: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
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
        self._doc_tf = []
        self._doc_lengths = []
        df: Counter[str] = Counter()

        for chunk in self.chunks:
            combined = f"{chunk.section_id} {chunk.parent_heading} {chunk.title} {chunk.content}"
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

    @property
    def valid_section_ids(self) -> set[str]:
        return {c.section_id for c in self.chunks}

    def retrieve(self, query: str, top_k: int = 5) -> list[PolicyChunk]:
        """Return top-k policy clauses ranked by Okapi BM25 score."""
        q_tokens = _tokenize(query)
        if not q_tokens:
            return [c.model_copy(update={"score": 0.0}) for c in self.chunks[:top_k]]

        scored: list[PolicyChunk] = []
        for chunk, tf_map, dl in zip(self.chunks, self._doc_tf, self._doc_lengths):
            score = 0.0
            norm = 1.0 - self.b + self.b * (dl / self._avgdl)
            for term in q_tokens:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                score += idf * ((tf * (self.k1 + 1.0)) / (tf + self.k1 * norm))
            scored.append(chunk.model_copy(update={"score": round(score, 4)}))

        scored.sort(key=lambda c: (-c.score, c.section_id))
        return scored[:top_k]

    def get_all_chunks(self) -> list[PolicyChunk]:
        return list(self.chunks)
