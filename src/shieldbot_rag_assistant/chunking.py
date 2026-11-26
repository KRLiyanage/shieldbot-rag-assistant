"""R2 - Structure-aware chunking.

Rules:
  * Split on markdown headings (H1/H2/H3), never on raw character counts.
  * Tables are NEVER split. A table always travels with its heading.
  * Every chunk starts with a context header (document title, product, section path)
    so "waiting period" in Health vs Life can be told apart.
  * Every chunk keeps the document metadata (status, audience, ...) for filtering (R3/R4).
  * Cross-references (`file.md`) are captured in metadata for multi-document answers.
"""
import re
from dataclasses import dataclass, field

from .config import MAX_CHUNK_CHARS
from .ingest import Document, load_documents

_HEADING = re.compile(r"^(#{1,3})\s+(.*\S)\s*$")
_TABLE_LINE = re.compile(r"^\s*\|")
_FILE_REF = re.compile(r"`([\w\-]+\.md)`")


@dataclass
class Chunk:
    chunk_id: str
    text: str                  # what we embed / BM25-index / show to the LLM
    content: str               # raw section text (no header)
    section: str               # last heading, e.g. "4. Waiting Periods"
    section_path: str          # e.g. "Health Shield Plus ... > 4. Waiting Periods"
    has_table: bool
    doc: Document = field(repr=False, default=None)
    refs: list[str] = field(default_factory=list)   # cross-referenced files

    @property
    def citation(self) -> str:
        if self.section_path == self.doc.title:      # H1-only section
            return self.doc.title
        return f"{self.doc.title} — {self.section}"

    def metadata(self) -> dict:
        """Flat, scalar-only metadata (Chroma-friendly)."""
        d = self.doc
        return {
            "chunk_id": self.chunk_id, "doc_id": d.doc_id, "title": d.title,
            "product": d.product, "doc_type": d.doc_type, "version": d.version,
            "effective_date": d.effective_date, "status": d.status,
            "audience": d.audience, "source_file": d.source_file,
            "section": self.section, "section_path": self.section_path,
            "has_table": self.has_table, "refs": "|".join(self.refs),
            "citation": self.citation,
        }


def _split_sections(body: str) -> list[tuple[list[str], list[str]]]:
    """Return [(heading_path, lines)] split on headings. Empty sections are dropped."""
    sections, path_state = [], {1: None, 2: None, 3: None}
    cur_lines: list[str] = []

    def current_path():
        return [path_state[l] for l in (1, 2, 3) if path_state[l]]

    def flush():
        if "".join(cur_lines).strip():
            sections.append((current_path(), cur_lines.copy()))
        cur_lines.clear()

    for line in body.splitlines():
        m = _HEADING.match(line)
        if m:
            flush()
            level, title = len(m.group(1)), m.group(2).strip()
            path_state[level] = title
            for deeper in range(level + 1, 4):
                path_state[deeper] = None
        else:
            cur_lines.append(line)
    flush()
    return sections


def _split_blocks(lines: list[str]) -> list[tuple[str, bool]]:
    """Group lines into blocks: contiguous table lines = one block (is_table=True);
    other text split on blank lines."""
    blocks, buf, buf_is_table = [], [], False

    def flush():
        nonlocal buf
        text = "\n".join(buf).strip("\n")
        if text.strip():
            blocks.append((text, buf_is_table))
        buf = []

    for line in lines:
        is_t = bool(_TABLE_LINE.match(line))
        if not line.strip():
            flush(); continue
        if buf and is_t != buf_is_table:
            flush()
        buf_is_table = is_t
        buf.append(line)
    flush()
    return blocks


def _pack(blocks: list[tuple[str, bool]], max_chars: int) -> list[list[tuple[str, bool]]]:
    """Greedy-pack blocks into groups <= max_chars. A table is never broken."""
    groups, cur, size = [], [], 0
    for text, is_t in blocks:
        if cur and size + len(text) > max_chars:
            groups.append(cur); cur, size = [], 0
        cur.append((text, is_t)); size += len(text) + 2
    if cur:
        groups.append(cur)
    return groups


def chunk_document(doc: Document, max_chars: int = MAX_CHUNK_CHARS) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path, lines in _split_sections(doc.body):
        # path[0] is the H1 (usually a repeat of the title) -> only keep deeper headings
        sub = path[1:]
        section = sub[-1] if sub else (path[-1] if path else doc.title)
        section_path = " > ".join([doc.title] + sub)
        for group in _pack(_split_blocks(lines), max_chars):
            content = "\n\n".join(t for t, _ in group)
            header = (f"Document: {doc.title}\nProduct: {doc.product}\n"
                      f"Section: {section_path}")
            chunks.append(Chunk(
                chunk_id=f"{doc.doc_id}#{len(chunks):02d}",
                text=f"{header}\n\n{content}",
                content=content,
                section=section,
                section_path=section_path,
                has_table=any(t for _, t in group),
                doc=doc,
                refs=sorted(set(_FILE_REF.findall(content))),
            ))
    return chunks


def chunk_all(docs: list[Document] | None = None) -> list[Chunk]:
    docs = docs if docs is not None else load_documents()
    return [c for d in docs for c in chunk_document(d)]


# ---------- self-check: python -m shieldbot_rag_assistant.chunking ----------
def _tables_in(body: str) -> list[str]:
    return [t for t, is_t in _split_blocks(body.splitlines()) if is_t]


if __name__ == "__main__":
    docs = load_documents()
    chunks = chunk_all(docs)
    print(f"{len(docs)} documents -> {len(chunks)} chunks "
          f"(avg {sum(len(c.text) for c in chunks)//len(chunks)} chars, "
          f"max {max(len(c.text) for c in chunks)})")

    # Table integrity: every table must sit whole inside ONE chunk
    broken, total = 0, 0
    for d in docs:
        dc = [c for c in chunks if c.doc is d]
        for t in _tables_in(d.body):
            total += 1
            if not any(t in c.content for c in dc):
                broken += 1
                print("  !! split table in", d.source_file)
    print(f"Tables kept whole: {total - broken}/{total}")
    print(f"Chunks with refs : {sum(1 for c in chunks if c.refs)}")

    print("\n--- sample: Health 2026 waiting periods ---")
    for c in chunks:
        if c.doc.source_file == "health_shield_plus_policy_2026.md" and "Waiting" in c.section:
            print(c.text); print("metadata:", c.metadata()); break
