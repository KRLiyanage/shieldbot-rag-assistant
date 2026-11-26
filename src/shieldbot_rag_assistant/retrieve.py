"""Steps 5 + 6 - Metadata filters (R3 version control, R4 audience control)
and hybrid retrieval (R5: BM25 + vector, merged with Reciprocal Rank Fusion)."""
from dataclasses import dataclass

import numpy as np

from .chunking import Chunk
from .config import RRF_K, TOP_K_BM25, TOP_K_RERANK_INPUT, TOP_K_VECTOR
from .index import Index, tokenize


@dataclass
class Hit:
    chunk: Chunk
    score: float
    vec_rank: int | None = None
    bm25_rank: int | None = None
    rerank_score: float | None = None      # set by rerank.py


def is_allowed(chunk: Chunk, mode: str = "customer", include_superseded: bool = False) -> bool:
    """R3: superseded docs are excluded by default.
    R4: customer mode never sees audience=internal."""
    if chunk.doc.status != "active" and not include_superseded:
        return False
    if chunk.doc.audience != "public" and mode != "staff":
        return False
    return True


def hybrid_search(index: Index, query: str, mode: str = "customer",
                  k_vec: int = TOP_K_VECTOR, k_bm25: int = TOP_K_BM25,
                  k_final: int = TOP_K_RERANK_INPUT, include_superseded: bool = False,
                  use_vector: bool = True, use_bm25: bool = True) -> list[Hit]:
    if mode not in ("customer", "staff"):
        raise ValueError("mode must be 'customer' or 'staff'")

    # Filters are applied BEFORE ranking, so forbidden chunks can never leak in.
    allowed = np.array([is_allowed(c, mode, include_superseded) for c in index.chunks])
    ranks: dict[int, Hit] = {}

    def add(idx_list, field):
        for rank, i in enumerate(idx_list, start=1):
            h = ranks.setdefault(int(i), Hit(index.chunks[int(i)], 0.0))
            setattr(h, field, rank)
            h.score += 1.0 / (RRF_K + rank)

    if use_vector:
        qv = index.embed_fn([query])[0]
        sims = np.where(allowed, index.emb @ qv, -np.inf)
        add([i for i in np.argsort(-sims)[:k_vec] if np.isfinite(sims[i])], "vec_rank")

    if use_bm25:
        scores = np.where(allowed, index.bm25.get_scores(tokenize(query)), -np.inf)
        add([i for i in np.argsort(-scores)[:k_bm25] if scores[i] > 0], "bm25_rank")

    return sorted(ranks.values(), key=lambda h: -h.score)[:k_final]


if __name__ == "__main__":                       # python -m shieldbot_rag_assistant.retrieve
    from .index import build_index
    idx = build_index()
    for q, mode in [("What is the waiting period for pre-existing conditions under Health Shield Plus?", "customer"),
                    ("What commission do agents earn on life policies?", "customer"),
                    ("What commission do agents earn on life policies?", "staff"),
                    ("Is the Batticaloa branch open on Saturday?", "customer")]:
        print(f"\n=== [{mode}] {q}")
        for h in hybrid_search(idx, q, mode)[:5]:
            c = h.chunk
            print(f"  {h.score:.4f} vec={h.vec_rank} bm25={h.bm25_rank} | "
                  f"{c.doc.source_file} | {c.section} | status={c.doc.status} audience={c.doc.audience}")
