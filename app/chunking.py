"""Structure-aware chunking engine for procurement documents.

Key engineering principle:
"Chunking is not just splitting text. It defines the retrieval units
the rest of the RAG system will work with."
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from app.models import Chunk, ChunkType, Document, DocumentElement, ElementType

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ChunkingConfig:
    """Configurable parameters for structure-aware document chunking."""

    max_chunk_chars: int = 1200
    min_chunk_chars: int = 150
    overlap_chars: int = 100
    preserve_tables: bool = True
    table_repeat_headers: bool = True
    include_section_context: bool = True
    clause_delimiter_patterns: list[str] = field(
        default_factory=lambda: [
            r"^(\d+(\.\d+)*)\s+",              # 1.1, 12.3.1
            r"^(Section|Clause|Article)\s+\d+", # Section 4, Clause 12
            r"^\([a-z0-9]+\)\s+",              # (a), (1), (i)
        ]
    )


DEFAULT_CONFIG = ChunkingConfig()


# ══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def _is_clause_header(text: str, patterns: list[str]) -> bool:
    """Check if line or heading matches a legal/procurement clause pattern."""
    clean_text = text.lstrip("#* \t").strip()
    return any(re.match(p, clean_text, re.IGNORECASE) for p in patterns)


def _determine_chunk_type(element_types: list[ElementType], has_clause: bool) -> str:
    """Determine high-level chunk type category from element types."""
    unique_types = set(element_types)
    if unique_types == {ElementType.TABLE}:
        return ChunkType.TABLE
    if unique_types == {ElementType.LIST}:
        return ChunkType.LIST
    if has_clause:
        return ChunkType.CLAUSE
    if unique_types == {ElementType.HEADING}:
        return ChunkType.SECTION
    if unique_types == {ElementType.PARAGRAPH}:
        return ChunkType.PARAGRAPH
    return ChunkType.MIXED


def _split_text_cleanly(
    text: str,
    max_chars: int,
    overlap_chars: int = 0,
    prefix_context: str | None = None,
) -> list[str]:
    """Split oversized text along sentence/paragraph boundaries without cutting words."""
    if len(text) <= max_chars:
        return [text]

    paragraphs = text.split("\n\n")
    sub_chunks: list[str] = []
    current_chunk = ""

    prefix_len = len(prefix_context) + 2 if prefix_context else 0
    effective_max = (max_chars - prefix_len) if (max_chars - prefix_len) > 200 else max_chars

    for para in paragraphs:
        if len(current_chunk) + len(para) + 2 <= effective_max:
            current_chunk = f"{current_chunk}\n\n{para}" if current_chunk else para
        else:
            if current_chunk:
                content = f"{prefix_context}\n\n{current_chunk}" if prefix_context and not current_chunk.startswith(prefix_context) else current_chunk
                sub_chunks.append(content)
                # Compute overlap tail if configured
                if overlap_chars > 0 and len(current_chunk) > overlap_chars:
                    current_chunk = current_chunk[-overlap_chars:].strip()
                else:
                    current_chunk = ""

            # If single paragraph is still larger than effective_max, split by sentence
            if len(para) > effective_max:
                sentences = re.split(r"(?<=[.?!])\s+", para)
                for sentence in sentences:
                    if len(current_chunk) + len(sentence) + 1 <= effective_max:
                        current_chunk = f"{current_chunk} {sentence}".strip()
                    else:
                        if current_chunk:
                            content = f"{prefix_context}\n\n{current_chunk}" if prefix_context and not current_chunk.startswith(prefix_context) else current_chunk
                            sub_chunks.append(content)
                        current_chunk = sentence
            else:
                current_chunk = para

    if current_chunk:
        content = f"{prefix_context}\n\n{current_chunk}" if prefix_context and not current_chunk.startswith(prefix_context) else current_chunk
        sub_chunks.append(content)

    return sub_chunks


def _split_markdown_table(
    table_content: str,
    max_chars: int,
    repeat_headers: bool = True,
    section_context: str | None = None,
) -> list[str]:
    """Split oversized markdown tables while optionally retaining table headers on each piece."""
    lines = [line.strip() for line in table_content.strip().split("\n") if line.strip()]
    if len(table_content) <= max_chars or len(lines) <= 2:
        return [table_content]

    # Markdown table header + separator
    header_line = lines[0] if lines else ""
    separator_line = lines[1] if len(lines) > 1 and "---" in lines[1] else ""

    header_block = f"{header_line}\n{separator_line}" if separator_line else header_line
    data_rows = lines[2:] if separator_line else lines[1:]

    sub_tables: list[str] = []
    current_rows: list[str] = []
    current_len = len(header_block)

    for row in data_rows:
        row_len = len(row) + 1
        if current_len + row_len > max_chars and current_rows:
            table_text = f"{header_block}\n" + "\n".join(current_rows) if repeat_headers else "\n".join(current_rows)
            sub_tables.append(table_text)
            current_rows = [row]
            current_len = len(header_block) + row_len
        else:
            current_rows.append(row)
            current_len += row_len

    if current_rows:
        table_text = f"{header_block}\n" + "\n".join(current_rows) if repeat_headers else "\n".join(current_rows)
        sub_tables.append(table_text)

    return sub_tables or [table_content]


def _build_chunk(
    elements: list[DocumentElement],
    document_id: str,
    chunk_index: int,
    source_path_str: str,
    parser_name: str,
    vendor: str | None = None,
    document_type: str | None = None,
    section: str | None = None,
    parent_section: str | None = None,
    override_content: str | None = None,
    chunk_type_override: str | None = None,
    config: ChunkingConfig | None = None,
) -> Chunk:
    """Helper function to construct a well-formed Chunk with complete metadata and provenance."""
    config = config or DEFAULT_CONFIG
    content = override_content if override_content is not None else "\n\n".join(e.content.strip() for e in elements)
    element_ids = [e.element_id for e in elements]
    element_types = [e.element_type for e in elements]

    pages = sorted(list({e.page_number for e in elements if e.page_number is not None}))
    start_page = pages[0] if pages else None
    end_page = pages[-1] if pages else None

    chunk_id = f"{document_id}-chunk-{chunk_index:04d}"

    has_clause = any(
        _is_clause_header(e.content, config.clause_delimiter_patterns)
        for e in elements
        if e.element_type in (ElementType.HEADING, ElementType.PARAGRAPH)
    )

    resolved_chunk_type = chunk_type_override or _determine_chunk_type(element_types, has_clause)

    metadata = {
        "source_path": source_path_str,
        "parser": parser_name,
        "element_count": str(len(elements)),
        "primary_element_type": element_types[0] if element_types else "unknown",
        "chunk_type": str(resolved_chunk_type),
    }
    if section:
        metadata["section"] = section
    if parent_section:
        metadata["parent_section"] = parent_section
    if vendor:
        metadata["vendor"] = vendor
    if document_type:
        metadata["document_type"] = document_type

    return Chunk(
        chunk_id=chunk_id,
        document_id=document_id,
        content=content,
        element_ids=element_ids,
        element_types=element_types,
        page_numbers=pages,
        start_page=start_page,
        end_page=end_page,
        char_count=len(content),
        vendor=vendor,
        document_type=document_type,
        section=section,
        parent_section=parent_section,
        chunk_type=str(resolved_chunk_type),
        order=chunk_index,
        metadata=metadata,
    )


# ══════════════════════════════════════════════════════════════════════════════
# MAIN STRUCTURE-AWARE CHUNKING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def chunk_document(
    doc: Document,
    config: ChunkingConfig | None = None,
    max_chunk_chars: int | None = None,
    min_chunk_chars: int | None = None,
) -> list[Chunk]:
    """Convert a canonical Document into structure-aware, retrieval-ready Chunks.

    Maintains section context, preserves tabular integrity, groups clauses with their
    substantive paragraphs, and attaches comprehensive provenance metadata.
    """
    cfg = config or DEFAULT_CONFIG
    if max_chunk_chars is not None:
        cfg = ChunkingConfig(
            max_chunk_chars=max_chunk_chars,
            min_chunk_chars=min_chunk_chars or cfg.min_chunk_chars,
            overlap_chars=cfg.overlap_chars,
            preserve_tables=cfg.preserve_tables,
            table_repeat_headers=cfg.table_repeat_headers,
            include_section_context=cfg.include_section_context,
            clause_delimiter_patterns=cfg.clause_delimiter_patterns,
        )

    valid_elements = [e for e in doc.elements if e.content and e.content.strip()]
    if not valid_elements:
        return []

    chunks: list[Chunk] = []
    chunk_index = 0
    current_elements: list[DocumentElement] = []
    current_len = 0

    source_path_str = str(doc.source_path)
    parser_name = doc.metadata.data.get("parser", "router")
    vendor = doc.metadata.data.get("vendor")
    document_type = doc.metadata.data.get("source_format") or doc.file_type

    current_h1_section: str | None = None
    current_sub_section: str | None = None

    def flush_current():
        nonlocal chunk_index, current_elements, current_len
        if current_elements:
            active_section = current_sub_section or current_h1_section or current_elements[0].section
            chunks.append(
                _build_chunk(
                    elements=current_elements,
                    document_id=doc.document_id,
                    chunk_index=chunk_index,
                    source_path_str=source_path_str,
                    parser_name=parser_name,
                    vendor=vendor,
                    document_type=document_type,
                    section=active_section,
                    parent_section=current_h1_section,
                    config=cfg,
                )
            )
            chunk_index += 1
            current_elements = []
            current_len = 0

    for elem in valid_elements:
        elem_content = elem.content.strip()
        elem_len = len(elem_content)

        # ── 1. Heading Elements (Structure / Section Boundaries) ──────────────
        if elem.element_type == ElementType.HEADING:
            is_h1 = elem_content.startswith("# ") and not elem_content.startswith("## ")
            heading_title = elem_content.lstrip("#").strip()

            if is_h1:
                current_h1_section = heading_title
                current_sub_section = None
            else:
                current_sub_section = heading_title

            # If we've already accumulated substantial content, flush prior section content
            if current_len >= cfg.min_chunk_chars:
                flush_current()

            current_elements.append(elem)
            current_len += elem_len + 2
            continue

        # ── 2. Table Elements (Preserve Table Integrity) ──────────────────────
        if elem.element_type == ElementType.TABLE:
            flush_current()
            active_sec = elem.section or current_sub_section or current_h1_section

            if elem_len <= cfg.max_chunk_chars or not cfg.preserve_tables:
                chunks.append(
                    _build_chunk(
                        elements=[elem],
                        document_id=doc.document_id,
                        chunk_index=chunk_index,
                        source_path_str=source_path_str,
                        parser_name=parser_name,
                        vendor=vendor,
                        document_type=document_type,
                        section=active_sec,
                        parent_section=current_h1_section,
                        chunk_type_override=ChunkType.TABLE,
                        config=cfg,
                    )
                )
                chunk_index += 1
            else:
                # Split large tables by rows with repeated headers
                sub_tables = _split_markdown_table(
                    elem_content,
                    max_chars=cfg.max_chunk_chars,
                    repeat_headers=cfg.table_repeat_headers,
                    section_context=active_sec,
                )
                for part in sub_tables:
                    chunks.append(
                        _build_chunk(
                            elements=[elem],
                            document_id=doc.document_id,
                            chunk_index=chunk_index,
                            source_path_str=source_path_str,
                            parser_name=parser_name,
                            vendor=vendor,
                            document_type=document_type,
                            section=active_sec,
                            parent_section=current_h1_section,
                            override_content=part,
                            chunk_type_override=ChunkType.TABLE,
                            config=cfg,
                        )
                    )
                    chunk_index += 1
            continue

        # ── 3. Single Very Large Elements (Oversized Paragraphs/Lists) ────────
        if elem_len > cfg.max_chunk_chars:
            flush_current()
            active_sec = elem.section or current_sub_section or current_h1_section
            prefix_ctx = f"[Section: {active_sec}]" if cfg.include_section_context and active_sec else None

            text_parts = _split_text_cleanly(
                elem_content,
                max_chars=cfg.max_chunk_chars,
                overlap_chars=cfg.overlap_chars,
                prefix_context=prefix_ctx,
            )
            for part in text_parts:
                chunks.append(
                    _build_chunk(
                        elements=[elem],
                        document_id=doc.document_id,
                        chunk_index=chunk_index,
                        source_path_str=source_path_str,
                        parser_name=parser_name,
                        vendor=vendor,
                        document_type=document_type,
                        section=active_sec,
                        parent_section=current_h1_section,
                        override_content=part,
                        config=cfg,
                    )
                )
                chunk_index += 1
            continue

        # ── 4. Clause / Paragraph / List Accumulation ─────────────────────────
        # Check if adding this element would exceed max chunk size
        if current_len + elem_len + 2 > cfg.max_chunk_chars and current_elements:
            flush_current()

        current_elements.append(elem)
        current_len += elem_len + 2

    # Flush any remaining buffer
    flush_current()

    return chunks


# ══════════════════════════════════════════════════════════════════════════════
# COMPARISON & BENCHMARKING ENGINE (NAIVE VS STRUCTURAL)
# ══════════════════════════════════════════════════════════════════════════════

def naive_fixed_chunk_document(
    doc: Document,
    chunk_size: int = 1200,
    overlap: int = 100,
) -> list[Chunk]:
    """Naive fixed-character chunking baseline that ignores structural boundaries and tables."""
    full_text = "\n\n".join(e.content.strip() for e in doc.elements if e.content and e.content.strip())
    if not full_text:
        return []

    chunks: list[Chunk] = []
    chunk_idx = 0
    step = chunk_size - overlap if chunk_size > overlap else chunk_size
    start = 0

    while start < len(full_text):
        end = min(start + chunk_size, len(full_text))
        slice_text = full_text[start:end]

        chunk = Chunk(
            chunk_id=f"{doc.document_id}-naive-{chunk_idx:04d}",
            document_id=doc.document_id,
            content=slice_text,
            element_ids=[],
            element_types=[],
            page_numbers=[],
            char_count=len(slice_text),
            order=chunk_idx,
            chunk_type="naive_fixed",
            metadata={
                "strategy": "naive_fixed",
                "start_char": str(start),
                "end_char": str(end),
            },
        )
        chunks.append(chunk)
        chunk_idx += 1
        if end >= len(full_text):
            break
        start += step

    return chunks


def compare_chunking_strategies(
    doc: Document,
    config: ChunkingConfig | None = None,
) -> dict[str, Any]:
    """Benchmark and compare naive fixed chunking vs structure-aware chunking."""
    cfg = config or DEFAULT_CONFIG

    # Run both strategies
    structural_chunks = chunk_document(doc, config=cfg)
    naive_chunks = naive_fixed_chunk_document(
        doc,
        chunk_size=cfg.max_chunk_chars,
        overlap=cfg.overlap_chars,
    )

    # Compute metrics
    struct_chars = [c.char_count for c in structural_chunks]
    naive_chars = [c.char_count for c in naive_chunks]

    struct_oversized = sum(1 for l in struct_chars if l > cfg.max_chunk_chars)
    naive_oversized = sum(1 for l in naive_chars if l > cfg.max_chunk_chars)

    # Measure metadata preservation
    struct_sections_retained = sum(1 for c in structural_chunks if c.section or c.metadata.get("section"))
    struct_provenance_retained = sum(1 for c in structural_chunks if len(c.element_ids) > 0 and c.start_page is not None)

    # Table preservation count
    total_tables_in_doc = sum(1 for e in doc.elements if e.element_type == ElementType.TABLE)
    struct_table_chunks = sum(1 for c in structural_chunks if c.chunk_type == ChunkType.TABLE)

    return {
        "document_id": doc.document_id,
        "element_count": len(doc.elements),
        "total_doc_chars": sum(len(e.content) for e in doc.elements),
        "structural": {
            "chunk_count": len(structural_chunks),
            "avg_chars": round(sum(struct_chars) / len(struct_chars), 1) if struct_chars else 0,
            "min_chars": min(struct_chars) if struct_chars else 0,
            "max_chars": max(struct_chars) if struct_chars else 0,
            "oversized_count": struct_oversized,
            "sections_preserved": struct_sections_retained,
            "provenance_preserved": struct_provenance_retained,
            "table_chunks_created": struct_table_chunks,
        },
        "naive": {
            "chunk_count": len(naive_chunks),
            "avg_chars": round(sum(naive_chars) / len(naive_chars), 1) if naive_chars else 0,
            "min_chars": min(naive_chars) if naive_chars else 0,
            "max_chars": max(naive_chars) if naive_chars else 0,
            "oversized_count": naive_oversized,
            "sections_preserved": 0,
            "provenance_preserved": 0,
            "table_chunks_created": 0,
        },
        "table_count_in_source": total_tables_in_doc,
    }


# ══════════════════════════════════════════════════════════════════════════════
# DEBUG & INSPECTION UTILITY
# ══════════════════════════════════════════════════════════════════════════════

def inspect_document_chunks(doc: Document, chunks: list[Chunk]) -> dict[str, Any]:
    """Inspect and format the structural hierarchy: Document -> Section -> Elements -> Chunks."""
    hierarchy: dict[str, Any] = {
        "document_id": doc.document_id,
        "filename": doc.filename,
        "total_elements": len(doc.elements),
        "total_chunks": len(chunks),
        "sections": {},
    }

    # Group chunks by section
    for c in chunks:
        sec = c.section or "Root Document"
        if sec not in hierarchy["sections"]:
            hierarchy["sections"][sec] = {
                "chunk_count": 0,
                "chunk_types": [],
                "page_range": f"{c.start_page or 'N/A'} - {c.end_page or 'N/A'}",
                "chunks": [],
            }

        hierarchy["sections"][sec]["chunk_count"] += 1
        hierarchy["sections"][sec]["chunk_types"].append(c.chunk_type)
        hierarchy["sections"][sec]["chunks"].append({
            "chunk_id": c.chunk_id,
            "type": c.chunk_type,
            "char_count": c.char_count,
            "element_ids": c.element_ids,
            "preview": c.content[:120].replace("\n", " ") + ("..." if len(c.content) > 120 else ""),
        })

    return hierarchy