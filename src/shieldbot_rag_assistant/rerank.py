"""Step 7 / R6 - LLM reranker.

Takes the ~20 chunks from hybrid search, asks the LLM to score each one 0-10 for the
question (one single call), and keeps the best few. If the LLM call or the JSON parsing
fails we silently fall back to the hybrid order, so the bot never breaks.
"""
import json
import re
import warnings

from .config import TOP_K_FINAL
from .retrieve import Hit

PROMPT = """You are a relevance judge for a customer-support assistant of Ceylon Shield Insurance (Sri Lanka).

Question: {question}

Below are numbered passages from the company's documents. Score EACH passage from 0 to 10 for how useful it is for answering the question.
Rules:
- 10 = contains the exact fact(s) needed. 0 = irrelevant.
- Match the product, plan and situation in the question (Health vs Life vs Motor vs Home vs Travel; Silver vs Gold vs Platinum; private car vs motorcycle). A passage about a DIFFERENT product that only shares words such as "waiting period", "excess" or "grace period" must score low.
- Some questions need facts from more than one passage or document. Give EVERY passage that holds a needed fact a high score.
Return ONLY JSON in this form, covering every passage number: {{"scores": {{"0": 8, "1": 0}}}}

Passages:
{passages}"""


def parse_scores(raw: str, n: int) -> dict[int, float] | None:
    """Pull {"scores": {...}} out of the LLM reply (tolerates ```json fences / extra text)."""
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
        raw_scores = data.get("scores", data)
        out = {int(k): float(v) for k, v in raw_scores.items() if 0 <= int(k) < n}
    except (ValueError, TypeError, AttributeError):
        return None
    return out or None


def rerank(question: str, hits: list[Hit], top_n: int = TOP_K_FINAL, chat_fn=None) -> list[Hit]:
    if not hits:
        return hits
    if chat_fn is None:
        from .llm import chat as chat_fn

    passages = "\n\n".join(
        f"[{i}] ({h.chunk.citation})\n{h.chunk.content[:700]}" for i, h in enumerate(hits))
    try:
        raw = chat_fn([{"role": "user",
                        "content": PROMPT.format(question=question, passages=passages)}])
        scores = parse_scores(raw, len(hits))
    except Exception as e:                        # network / API problem
        warnings.warn(f"rerank failed ({e}); using hybrid order")
        scores = None
    if scores is None:
        return hits[:top_n]

    for i, h in enumerate(hits):
        h.rerank_score = scores.get(i, 0.0)
    # best LLM score first; ties keep the hybrid (RRF) order
    return sorted(hits, key=lambda h: (-h.rerank_score, -h.score))[:top_n]
