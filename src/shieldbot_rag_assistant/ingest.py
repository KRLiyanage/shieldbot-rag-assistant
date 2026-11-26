"""R1 - Smart ingestion: load .md files and parse YAML front matter into metadata."""
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import KB_DIR

_FRONT_MATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n(.*)\Z", re.S)


@dataclass
class Document:
    doc_id: str
    title: str
    product: str
    doc_type: str
    version: str
    effective_date: str
    status: str            # active | superseded
    audience: str          # public | internal
    source_file: str       # e.g. health_shield_plus_policy_2026.md
    folder: str            # e.g. 02_health
    body: str
    extra: dict = field(default_factory=dict)  # supersedes, superseded_by, expiry_date, confidentiality...


def parse_document(path: Path, kb_dir: Path = KB_DIR) -> Document | None:
    """Return a Document, or None if the file has no YAML front matter (e.g. README.md)."""
    text = path.read_text(encoding="utf-8")
    m = _FRONT_MATTER.match(text)
    if not m:
        return None
    meta = yaml.safe_load(m.group(1)) or {}
    body = m.group(2)
    known = {"doc_id", "title", "product", "doc_type", "version",
             "effective_date", "status", "audience"}
    return Document(
        doc_id=str(meta["doc_id"]),
        title=str(meta["title"]),
        product=str(meta.get("product", "general")),
        doc_type=str(meta.get("doc_type", "")),
        version=str(meta.get("version", "")),
        effective_date=str(meta.get("effective_date", "")),
        status=str(meta.get("status", "active")),
        audience=str(meta.get("audience", "public")),
        source_file=path.name,
        folder=path.parent.name,
        body=body,
        extra={k: str(v) for k, v in meta.items() if k not in known},
    )


def load_documents(kb_dir: Path = KB_DIR) -> list[Document]:
    docs = []
    for p in sorted(Path(kb_dir).rglob("*.md")):
        d = parse_document(p, Path(kb_dir))
        if d is not None:
            docs.append(d)
    return docs


if __name__ == "__main__":
    ds = load_documents()
    print(f"Loaded {len(ds)} documents from {KB_DIR}")
    for d in ds:
        print(f"  {d.doc_id:11} {d.status:11} {d.audience:9} {d.source_file}")
