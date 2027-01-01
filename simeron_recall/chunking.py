"""Sentence- and paragraph-aware document chunking helper (zero external dependencies)."""
from __future__ import annotations

import re
from typing import Any

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?;;])\s+")


def chunk_text(
    text: str,
    chunk_size: int = 280,
    chunk_overlap: int = 40,
) -> list[str]:
    """Split a long document into clean, overlapping word-budgeted chunks without cutting mid-sentence.

    Args:
        text: Input document string (any Unicode script, including English and Greek).
        chunk_size: Target maximum words per chunk (default 280, ~350-450 subword tokens).
        chunk_overlap: Word overlap carried between consecutive chunks (default 40).

    Returns:
        Non-empty list of clean text chunks (or `[]` if input is blank).
    """
    if chunk_size < 16:
        raise ValueError(f"chunk_size must be >= 16, got {chunk_size}")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(f"chunk_overlap must be in [0, {chunk_size - 1}], got {chunk_overlap}")

    raw = str(text or "").strip()
    if not raw:
        return []
    words = raw.split()
    if len(words) <= chunk_size:
        return [raw]

    # Split into paragraph -> sentence atomic units
    units: list[str] = []
    for para in re.split(r"\n{2,}", raw):
        p = para.strip()
        if not p:
            continue
        sents = [s.strip() for s in _SENT_SPLIT_RE.split(p) if s.strip()]
        for s in sents:
            sw = s.split()
            if len(sw) <= chunk_size:
                units.append(s)
            else:
                # Hard-wrap an exceptionally long single sentence/table cleanly on word boundaries
                step = max(1, chunk_size - chunk_overlap)
                for i in range(0, len(sw), step):
                    piece = " ".join(sw[i : i + chunk_size]).strip()
                    if piece:
                        units.append(piece)
                    if i + chunk_size >= len(sw):
                        break

    chunks: list[str] = []
    cur_units: list[str] = []
    cur_words = 0

    for u in units:
        uw = len(u.split())
        if cur_units and (cur_words + uw) > chunk_size:
            chunks.append(" ".join(cur_units))
            # Carry trailing overlap units up to chunk_overlap words
            if chunk_overlap > 0:
                ov_units: list[str] = []
                ov_words = 0
                for prev in reversed(cur_units):
                    pw = len(prev.split())
                    if ov_words + pw > chunk_overlap:
                        break
                    ov_units.append(prev)
                    ov_words += pw
                ov_units.reverse()
                cur_units = ov_units
                cur_words = ov_words
            else:
                cur_units = []
                cur_words = 0
        cur_units.append(u)
        cur_words += uw

    if cur_units:
        last_chunk = " ".join(cur_units)
        if not chunks or last_chunk != chunks[-1]:
            chunks.append(last_chunk)
    return chunks


def chunk_documents(
    documents: list[str],
    metadata: list[dict[str, Any]] | None = None,
    chunk_size: int = 280,
    chunk_overlap: int = 40,
) -> tuple[list[str], list[dict[str, Any]] | None]:
    """Chunk a list of documents while propagating per-document metadata and `doc_index`/`chunk_index`."""
    if metadata is not None and len(metadata) != len(documents):
        raise ValueError(f"metadata length ({len(metadata)}) must match documents length ({len(documents)})")
    out_chunks: list[str] = []
    out_meta: list[dict[str, Any]] = []
    has_meta = metadata is not None
    for doc_i, doc in enumerate(documents):
        pieces = chunk_text(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        base_m = dict(metadata[doc_i]) if (has_meta and metadata is not None and metadata[doc_i]) else {}
        for ch_i, piece in enumerate(pieces):
            out_chunks.append(piece)
            if has_meta:
                m = dict(base_m)
                m.setdefault("doc_index", doc_i)
                m.setdefault("chunk_index", ch_i)
                out_meta.append(m)
    return out_chunks, (out_meta if has_meta else None)
