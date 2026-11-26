"""Quick retrieval check on the eval set (Hit@k + MRR) - no LLM calls.
  uv run python -m shieldbot_rag_assistant.check_retrieval            # hybrid (needs API key)
  uv run python -m shieldbot_rag_assistant.check_retrieval --mode bm25
  uv run python -m shieldbot_rag_assistant.check_retrieval --mode vector
  uv run python -m shieldbot_rag_assistant.check_retrieval --rerank   # after Step 7
"""
import argparse
import re

import numpy as np
import pandas as pd

from .config import EVAL_CSV
from .index import build_index
from .rerank import rerank
from .retrieve import hybrid_search


def expected_files(cell) -> list[str]:
    return re.findall(r"[\w\-]+\.md", str(cell)) if isinstance(cell, str) else []


def main(mode: str = "hybrid", use_rerank: bool = False):
    ks = (1, 3, 5) if use_rerank else (1, 3, 5, 10)
    df = pd.read_csv(EVAL_CSV)
    # Retrieval metrics only for questions whose answer lives in a PUBLIC document
    # (Q16 -> internal doc, Q17 -> no source: those are guardrail tests)
    df = df[df["source_documents"].notna() & ~df["source_documents"].str.contains("internal", na=False)]

    idx = build_index(embed_fn=(lambda t: np.zeros((len(t), 1))) if mode == "bm25" else None)
    kw = dict(use_vector=mode != "bm25", use_bm25=mode != "vector")

    ranks = []
    print(f"mode={mode}  rerank={use_rerank}  questions={len(df)}\n")
    for _, row in df.iterrows():
        exp = expected_files(row["source_documents"])
        hits = hybrid_search(idx, row["question"], "customer", **kw)
        if use_rerank:
            hits = rerank(row["question"], hits)          # top-5 after LLM rerank
        found = [i for i, h in enumerate(hits, 1) if h.chunk.doc.source_file in exp]
        rank = found[0] if found else None
        covered = {hits[i - 1].chunk.doc.source_file for i in found if i <= 10} & set(exp)
        ranks.append(rank)
        print(f"{row['id']}  first_rank={rank!s:>4}  docs_found={len(covered)}/{len(exp)}  {row['test_type']}")

    n = len(ranks)
    out = {"config": mode + ("+rerank" if use_rerank else ""), "questions": n}
    print()
    for k in ks:
        out[f"Hit@{k}"] = sum(1 for r in ranks if r and r <= k) / n
        print(f"Hit@{k:<2}: {out[f'Hit@{k}']:.0%}")
    out["MRR"] = sum(1 / r for r in ranks if r) / n
    print(f"MRR   : {out['MRR']:.3f}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["hybrid", "bm25", "vector"], default="hybrid")
    ap.add_argument("--rerank", action="store_true", help="apply LLM reranker (top-5)")
    a = ap.parse_args()
    main(a.mode, a.rerank)
