"""Basic RAG baseline (for the "baseline vs final" comparison in R10).

Deliberately naive - exactly the pattern from class:
  load raw files -> fixed-size character chunks -> embed -> vector top-5 -> answer.
  NO metadata parsing, NO status/audience filters, NO BM25, NO rerank,
  NO query rewriting, NO guardrails, NO citations.
"""
import numpy as np

from .chunking import Chunk
from .config import KB_DIR
from .ingest import Document, load_documents
from .index import Index, build_index
from .pipeline import Answer

SYSTEM = "You are a helpful assistant. Answer the question using the context below."


def fixed_chunks(docs: list[Document], size: int = 500, overlap: int = 50) -> list[Chunk]:
    chunks = []
    for d in docs:
        raw = (KB_DIR / d.folder / d.source_file).read_text(encoding="utf-8")   # whole raw file
        for n, start in enumerate(range(0, len(raw), size - overlap)):
            piece = raw[start:start + size]
            if piece.strip():
                chunks.append(Chunk(chunk_id=f"{d.doc_id}#b{n:02d}", text=piece, content=piece,
                                    section="", section_path=d.title, has_table=False, doc=d))
    return chunks


def build_baseline_index() -> Index:
    return build_index(chunks=fixed_chunks(load_documents()))


def ask_baseline(question: str, index: Index, k: int = 5, chat_fn=None) -> Answer:
    if chat_fn is None:
        from .llm import chat as chat_fn
    sims = index.emb @ index.embed_fn([question])[0]
    top = [index.chunks[i] for i in np.argsort(-sims)[:k]]          # no filters at all
    ctx = "\n---\n".join(c.content for c in top)
    text = (chat_fn([{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {question}"}]) or "").strip()
    srcs = [{"n": i, "citation": c.doc.title, "file": c.doc.source_file} for i, c in enumerate(top, 1)]
    return Answer(text, srcs, debug={"top_files": [c.doc.source_file for c in top]})
