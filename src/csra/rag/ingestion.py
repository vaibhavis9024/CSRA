"""Policy document parsing, section-aware chunking, and Qdrant ingestion CLI."""

from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from csra.rag.embeddings import EmbeddingService
from csra.rag.vector_store import PolicyVectorStore
from csra.schemas.support import PolicyChunk
from csra.utils.config import get_settings
from csra.utils.logging import setup_logging

logger = logging.getLogger(__name__)

DEFAULT_KB_DIR = Path("data/knowledge_base")


@dataclass
class PolicySection:
    """A single named section within a policy document."""

    heading: str
    content: str


@dataclass
class PolicyDocument:
    """Parsed policy Markdown document with metadata and sections."""

    policy_id: str
    title: str
    version: str
    effective_date: str
    policy_category: str
    source_file: str
    sections: list[PolicySection]


def _parse_frontmatter(text: str, source_file: str) -> tuple[dict[str, str], str]:
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"Missing YAML frontmatter in {source_file}")

    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        meta[key.strip()] = val.strip().strip('"').strip("'")

    required = ("policy_id", "title", "version", "effective_date")
    for req in required:
        if not meta.get(req):
            raise ValueError(f"Missing required metadata '{req}' in {source_file}")

    return meta, match.group(2).strip()


def parse_policy_document(path: str | Path) -> PolicyDocument:
    """Load and parse a Markdown policy file into metadata and sections."""
    file_path = Path(path)
    raw = file_path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"Empty policy document: {file_path.name}")

    meta, body = _parse_frontmatter(raw, file_path.name)
    sections: list[PolicySection] = []
    current_heading = "Overview"
    current_lines: list[str] = []

    for line in body.splitlines():
        if line.startswith("## "):
            if current_lines and "\n".join(current_lines).strip():
                sections.append(
                    PolicySection(heading=current_heading, content="\n".join(current_lines).strip())
                )
            current_heading = line[3:].strip()
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines and "\n".join(current_lines).strip():
        sections.append(
            PolicySection(heading=current_heading, content="\n".join(current_lines).strip())
        )

    if not sections:
        raise ValueError(f"No policy content sections found in {file_path.name}")

    return PolicyDocument(
        policy_id=meta["policy_id"],
        title=meta["title"],
        version=meta["version"],
        effective_date=meta["effective_date"],
        policy_category=meta.get("policy_category", ""),
        source_file=file_path.name,
        sections=sections,
    )


def chunk_policy_document(
    doc: PolicyDocument,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[PolicyChunk]:
    """Split a PolicyDocument into section-preserving PolicyChunk records."""
    chunks: list[PolicyChunk] = []
    step = max(1, chunk_size - chunk_overlap)

    for sec_idx, sec in enumerate(doc.sections):
        text = sec.content.strip()
        if not text:
            continue
        if len(text) <= chunk_size:
            slices = [text]
        else:
            slices = [text[i : i + chunk_size] for i in range(0, len(text), step)]

        for chunk_idx, slice_text in enumerate(slices):
            chunks.append(
                PolicyChunk(
                    chunk_id=f"{doc.policy_id}:{sec_idx}:{chunk_idx}",
                    policy_id=doc.policy_id,
                    policy_title=doc.title,
                    section=sec.heading,
                    version=doc.version,
                    effective_date=doc.effective_date,
                    policy_category=doc.policy_category,
                    content=slice_text.strip(),
                    score=0.0,
                    source_file=doc.source_file,
                )
            )
    return chunks


def load_and_chunk_policies(
    kb_dir: str | Path = DEFAULT_KB_DIR,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> tuple[list[PolicyDocument], list[PolicyChunk]]:
    """Load all .md policy documents from kb_dir and return (docs, chunks)."""
    base = Path(kb_dir)
    if not base.exists():
        raise FileNotFoundError(f"Knowledge base directory not found: {base}")

    docs: list[PolicyDocument] = []
    all_chunks: list[PolicyChunk] = []
    for md_file in sorted(base.glob("*.md")):
        doc = parse_policy_document(md_file)
        docs.append(doc)
        all_chunks.extend(chunk_policy_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
    return docs, all_chunks


def ingest_policies(
    kb_dir: str | Path = DEFAULT_KB_DIR,
    embedder: EmbeddingService | None = None,
    vector_store: PolicyVectorStore | None = None,
    reindex: bool = False,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> dict[str, int]:
    """Ingest policy documents into Qdrant and return indexing counts."""
    start = time.perf_counter()
    logger.info("Policy ingestion started (kb_dir=%s, reindex=%s)", kb_dir, reindex)

    docs, chunks = load_and_chunk_policies(kb_dir, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    settings = get_settings()
    emb = embedder or EmbeddingService(model_name=settings.embedding_model_name)
    store = vector_store or PolicyVectorStore(
        url=settings.qdrant_url,
        collection_name=settings.qdrant_collection_name,
        api_key=settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None,
    )

    if reindex:
        store.reset_collection(emb.dimension)
    else:
        store.ensure_collection(emb.dimension)

    vectors = emb.embed_documents([f"{c.policy_title} - {c.section}\n{c.content}" for c in chunks])
    upserted = store.upsert_chunks(chunks, vectors)

    duration_ms = (time.perf_counter() - start) * 1000.0
    logger.info(
        "Policy ingestion completed: docs=%d chunks=%d upserted=%d duration_ms=%.2f",
        len(docs),
        len(chunks),
        upserted,
        duration_ms,
    )
    return {"documents": len(docs), "chunks": len(chunks), "upserted": upserted}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ingesting or reindexing CSRA policy documents."""
    parser = argparse.ArgumentParser(description="Ingest CSRA policy documents into Qdrant")
    parser.add_argument("--kb-dir", default=str(DEFAULT_KB_DIR), help="Path to policy markdown folder")
    parser.add_argument("--reindex", action="store_true", help="Reset collection before indexing")
    args = parser.parse_args(argv)

    settings = get_settings()
    setup_logging(settings.log_level)
    stats = ingest_policies(
        kb_dir=args.kb_dir,
        reindex=args.reindex,
        chunk_size=settings.rag_chunk_size,
        chunk_overlap=settings.rag_chunk_overlap,
    )
    print(
        f"Indexed {stats['documents']} policy documents "
        f"({stats['chunks']} chunks, {stats['upserted']} upserted) "
        f"into '{settings.qdrant_collection_name}'."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
