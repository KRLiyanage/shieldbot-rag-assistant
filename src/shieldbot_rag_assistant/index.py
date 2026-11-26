"""Step 4 - Build the search indexes: dense (embeddings) + sparse (BM25).

The KB is tiny (~126 chunks) so the vector store is a normalised numpy matrix
(cosine = dot product). Embeddings are cached on disk so you pay for them once.
"""
import hashlib
import re
from dataclasses import dataclass
from typing import Callable

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk, chunk_all
from .config import CACHE_DIR, EMBED_MODEL

EmbedFn = Callable[[list[str]], np.ndarray]


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


@dataclass
class Index:
    chunks: list[Chunk]
    emb: np.ndarray
    embed_fn: EmbedFn
    bm25: BM25Okapi

    def by_source_file(self, name: str) -> list[Chunk]:
        return [c for c in self.chunks if c.doc.source_file == name]


def build_index(embed_fn: EmbedFn | None = None, chunks: list[Chunk] | None = None) -> Index:
    chunks = chunks if chunks is not None else chunk_all()
    texts = [c.text for c in chunks]

    if embed_fn is None:                      # real OpenAI embeddings + disk cache
        from .llm import embed
        embed_fn = embed
        key = hashlib.sha256((EMBED_MODEL + "\n".join(texts)).encode()).hexdigest()[:16]
        cache = CACHE_DIR / f"emb_{key}.npy"
        if cache.exists():
            emb = np.load(cache)
        else:
            emb = embed(texts)
            CACHE_DIR.mkdir(exist_ok=True)
            np.save(cache, emb)
    else:                                     # injected embedder (tests / bm25-only)
        emb = embed_fn(texts)

    return Index(chunks, emb, embed_fn, BM25Okapi([tokenize(t) for t in texts]))
