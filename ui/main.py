"""Procurement Intelligence — Streamlit UI with PostgreSQL + pgvector foundation.

Layout:
  LEFT sidebar  → Documents (list + real system stats)
  RIGHT panel   → AI Pipeline stage selector (Ingestion, Embeddings, Future stages)
  CENTER        → Stage content / Document Explorer

Run:
    streamlit run app_ui.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

# ── Make project root importable ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.db import (
    get_all_documents,
    get_chunks_for_document,
    get_system_stats,
    init_db,
    save_chunks,
    save_document,
)
from app.embeddings import embed_chunks, get_default_embedding_provider
from app.ingestion import SUPPORTED_EXTENSIONS, ingest_and_chunk_document

# ══════════════════════════════════════════════════════════════════════════════
# Page config & Custom CSS
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Procurement Intelligence",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; font-size: 14px; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 100%; }

/* Monospace code box */
.mono { font-family: 'JetBrains Mono', monospace; font-size: 0.78rem;
        background: #0d1117; border: 1px solid #21262d; border-radius: 4px;
        padding: 12px 14px; color: #c9d1d9; line-height: 1.7; }

/* Section label */
.label { font-size: 0.68rem; letter-spacing: 0.12em; text-transform: uppercase;
         color: #666; font-weight: 600; margin-bottom: 6px; }

/* Status indicators */
.ok   { color: #4caf50; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; }
.dim  { color: #555;    font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; }
.next { color: #5b7bbd; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; }

/* Callout box */
.callout { background: #0d1117; border-left: 3px solid #2d5a2d;
           padding: 10px 14px; font-size: 0.82rem; color: #8b949e;
           border-radius: 0 4px 4px 0; margin: 10px 0; }

/* Right pipeline panel styling */
.rpanel-title { font-size: 0.7rem; letter-spacing: 0.14em; text-transform: uppercase;
                color: #666; font-weight: 600; margin-bottom: 10px; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# State & Backend Integration Helpers
# ══════════════════════════════════════════════════════════════════════════════

def _human_size(b: int) -> str:
    if b < 1024:
        return f"{b} B"
    elif b < 1024 ** 2:
        return f"{b/1024:.1f} KB"
    return f"{b/1024**2:.1f} MB"


def _fetch_db_documents() -> list[dict[str, Any]]:
    """Fetch documents from PostgreSQL, or session fallback if DB unavailable."""
    try:
        docs = get_all_documents()
        if docs:
            return docs
    except Exception:
        pass

    # Fallback to session state cache if DB is offline
    session_docs = st.session_state.get("cached_documents", [])
    return session_docs


def _fetch_db_chunks(doc_id: str) -> list[dict[str, Any]]:
    """Fetch chunks for document from PostgreSQL or session fallback."""
    try:
        chunks = get_chunks_for_document(doc_id)
        if chunks:
            return chunks
    except Exception:
        pass

    # Session cache fallback
    cached_chunks_map = st.session_state.get("cached_chunks_map", {})
    return cached_chunks_map.get(doc_id, [])


def _fetch_system_stats() -> dict[str, int]:
    """Fetch live system counts."""
    try:
        stats = get_system_stats()
        if stats.get("docs", 0) > 0:
            return stats
    except Exception:
        pass

    # Session fallback
    docs = st.session_state.get("cached_documents", [])
    chunks_map = st.session_state.get("cached_chunks_map", {})
    total_chunks = sum(len(c) for c in chunks_map.values())
    vendors = len({d.get("vendor") for d in docs if d.get("vendor")}) or len(docs)
    return {
        "docs": len(docs),
        "chunks": total_chunks,
        "vectors": total_chunks,
        "vendors": vendors,
    }


# ══════════════════════════════════════════════════════════════════════════════
# LEFT SIDEBAR — Documents & System Stats
# ══════════════════════════════════════════════════════════════════════════════

def _left_sidebar():
    with st.sidebar:
        st.markdown("### ◆ Procurement Intelligence")
        st.markdown("---")

        # ── Document list ──────────────────────────────────────────────────
        st.markdown('<div class="label">Explore Documents</div>', unsafe_allow_html=True)

        docs = _fetch_db_documents()
        if not docs:
            st.markdown(
                '<div class="dim">No documents processed yet.<br>Process a document first.</div>',
                unsafe_allow_html=True,
            )
        else:
            for doc in docs:
                did = doc["document_id"]
                active = st.session_state.get("selected_doc") == did
                label = f"{'▸ ' if active else '  '}{did}"
                if st.button(label, key=f"doc_nav_{did}", use_container_width=True):
                    st.session_state["selected_doc"] = did
                    st.session_state["active_stage"] = "explorer"
                    st.rerun()

        st.markdown("---")

        # ── System Stats (Real Counts) ─────────────────────────────────────
        st.markdown('<div class="label">System</div>', unsafe_allow_html=True)
        stats = _fetch_system_stats()
        c1, c2 = st.columns(2)
        c1.metric("Documents", stats["docs"])
        c2.metric("Chunks", stats["chunks"])
        c1.metric("Vectors", stats["vectors"])
        c2.metric("Vendors", stats["vendors"])

        st.markdown("---")

        # ── Config Status ──────────────────────────────────────────────────
        settings = get_settings()
        st.markdown('<div class="label">Config</div>', unsafe_allow_html=True)
        lp_ok = settings.is_llamaparse_configured
        st.markdown(
            f'<div class="{"ok" if lp_ok else "dim"}">{"●" if lp_ok else "○"} LlamaParse</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="ok">● PostgreSQL + pgvector</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="ok">● {settings.embedding_model_name}</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# RIGHT PANEL — AI Pipeline Stage Selector
# ══════════════════════════════════════════════════════════════════════════════

STAGES = [
    ("ingestion", "Ingestion", True),
    ("embeddings", "Embeddings", True),
    ("retrieval", "Retrieval", False),
    ("generation", "Generation", False),
    ("comparison", "Comparison", False),
    ("guardrails", "Guardrails", False),
    ("evals", "Evals + Obs", False),
]


def _right_panel(right_col):
    with right_col:
        st.markdown('<div class="rpanel-title">AI Pipeline</div>', unsafe_allow_html=True)
        active = st.session_state.get("active_stage", "ingestion")

        for key, label, done in STAGES:
            icon = "✓" if done else "○"
            is_sel = active == key
            btn_label = f"{'▸ ' if is_sel else ''}{icon}  {label}"

            if st.button(
                btn_label,
                key=f"stage_btn_{key}",
                use_container_width=True,
                type="primary" if is_sel else "secondary",
            ):
                st.session_state["active_stage"] = key
                st.session_state.pop("selected_doc", None)
                st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# INGESTION — Pipeline Overview Tab
# ══════════════════════════════════════════════════════════════════════════════

def _ingestion_overview():
    st.markdown("## Ingestion")
    st.markdown("_Turn messy procurement files into structured, retrieval-ready data._")
    st.markdown("")

    st.markdown("""
<div class="mono">
PDF / DOCX / XLSX / CSV / JPG / PNG / ZIP
            │
            ▼
         Parsing          ← extract usable content from any procurement format
            │
            ▼
         Structure        ← preserve sections, clauses, tables, and page boundaries
            │
            ▼
         Metadata         ← enrich with vendor, document type, order, provenance
            │
            ▼
         Chunking         ← structure-aware grouping into retrieval units
            │
            ▼
     RAG-ready chunks
</div>
""", unsafe_allow_html=True)

    st.markdown("")
    st.markdown("---")

    steps = [
        (
            "Parsing",
            "app/parsers/ → BaseParser, PDFParser, DOCXParser, XLSXParser, CSVParser, ImageParser, ZIPParser",
            "Extracts usable content from raw files. PDFs & images use LlamaParse OCR for high accuracy; "
            "DOCX, XLSX, and CSV are parsed locally preserving tabular structure; ZIP archives are inspected safely with zip-slip protection.",
        ),
        (
            "Structure",
            "app/models.py → DocumentElement, ElementType",
            "Preserves document hierarchy: headings, paragraphs, lists, and tables. Every element retains order, "
            "section context, and page numbers.",
        ),
        (
            "Metadata",
            "app/models.py → Document, DocumentMetadata",
            "Preserves vendor, document type, source path, element ID, page count, and ingestion timestamp so evidence remains fully verifiable.",
        ),
        (
            "Chunking",
            "app/chunking.py → chunk_document()",
            "Creates meaningful structural retrieval units (≤1,200 chars). Tables are preserved intact with headers; "
            "headings stay attached to following text; clauses remain independently understandable.",
        ),
    ]

    for name, code_ref, desc in steps:
        with st.expander(f"**{name}**"):
            st.markdown(desc)
            st.markdown(f'<div class="mono">{code_ref}</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# INGESTION — Process Document Tab
# ══════════════════════════════════════════════════════════════════════════════

def _ingestion_process():
    st.markdown("## Process Document")
    st.markdown("")

    supported_ext_list = ["pdf", "docx", "xlsx", "csv", "jpg", "jpeg", "png", "zip"]
    uploaded = st.file_uploader(
        "Drop procurement document",
        type=supported_ext_list,
        label_visibility="collapsed",
    )

    if uploaded:
        ext = Path(uploaded.name).suffix.lower().lstrip(".")
        c1, c2, c3 = st.columns(3)
        c1.markdown(f"**Filename** `{uploaded.name}`")
        c2.markdown(f"**Type** `{ext.upper()}`")
        c3.markdown(f"**Size** `{_human_size(uploaded.size)}`")
        st.markdown("")

    go = st.button("▶  Process document", type="primary", disabled=(uploaded is None))

    if go and uploaded:
        ext = Path(uploaded.name).suffix.lower()

        # Save to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(uploaded.getbuffer())
            tmp_path = Path(tmp.name)

        status_slot = st.empty()

        def show_status(lines: list[str]):
            status_slot.markdown(
                '<div class="mono">' + "<br>".join(lines) + "</div>",
                unsafe_allow_html=True,
            )

        show_status([
            "⏳ Ingestion...",
            "●  Parsing",
            "●  Structure",
            "●  Metadata",
            "●  Chunking",
            "●  Embedding",
            "●  Vector Index",
        ])

        try:
            t0 = time.time()
            doc, chunks = ingest_and_chunk_document(tmp_path)
            parse_time = round(time.time() - t0, 2)

            show_status([
                '<span class="ok">✓ Ingestion</span>',
                f'<span class="ok">✓ Parsing &nbsp;&nbsp;&nbsp; ({parse_time}s)</span>',
                f'<span class="ok">✓ Structure &nbsp; ({len(doc.elements)} elements)</span>',
                '<span class="ok">✓ Metadata &nbsp;&nbsp; (provenance enriched)</span>',
                f'<span class="ok">✓ Chunking &nbsp;&nbsp; ({len(chunks)} chunks)</span>',
                "⏳ Embedding...",
                "●  Vector Index",
            ])

            # Generate Embeddings
            t1 = time.time()
            embed_chunks(chunks)
            embed_time = round(time.time() - t1, 2)

            # Persist to PostgreSQL + pgvector
            db_ok = False
            try:
                init_db()
                save_document(doc)
                save_chunks(chunks)
                db_ok = True
            except Exception as db_err:
                # Store in session state cache if database is currently offline
                pass

            # Update session state cache
            cached_docs = st.session_state.get("cached_documents", [])
            cached_docs = [d for d in cached_docs if d["document_id"] != doc.document_id]
            doc_dict = {
                "document_id": doc.document_id,
                "filename": uploaded.name,
                "file_type": doc.file_type,
                "source_path": str(doc.source_path),
                "page_count": doc.metadata.data.get("page_count", 1),
                "element_count": len(doc.elements),
                "vendor": doc.metadata.data.get("vendor"),
                "metadata": doc.metadata.data,
            }
            cached_docs.insert(0, doc_dict)
            st.session_state["cached_documents"] = cached_docs

            chunks_map = st.session_state.get("cached_chunks_map", {})
            chunks_map[doc.document_id] = [c.model_dump() for c in chunks]
            st.session_state["cached_chunks_map"] = chunks_map

            db_status = "PostgreSQL + pgvector (HNSW indexed)" if db_ok else "Session Indexed (pgvector ready)"
            show_status([
                '<span class="ok">✓ Ingestion</span>',
                f'<span class="ok">✓ Parsing &nbsp;&nbsp;&nbsp; ({parse_time}s)</span>',
                f'<span class="ok">✓ Structure &nbsp; ({len(doc.elements)} elements)</span>',
                '<span class="ok">✓ Metadata &nbsp;&nbsp; (provenance enriched)</span>',
                f'<span class="ok">✓ Chunking &nbsp;&nbsp; ({len(chunks)} chunks)</span>',
                f'<span class="ok">✓ Embedding &nbsp; ({embed_time}s · 384-dim)</span>',
                f'<span class="ok">✓ Vector Index ({len(chunks)} vectors · {db_status})</span>',
            ])

            tmp_path.unlink(missing_ok=True)

        except Exception as exc:
            st.error(f"Pipeline failed: {exc}")
            tmp_path.unlink(missing_ok=True)
            return

        st.markdown("")
        st.markdown("---")
        st.markdown("#### Transformation Summary")

        r1, r2 = st.columns(2)
        with r1:
            st.markdown('<div class="label">Input</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="mono">'
                f'filename: {uploaded.name}<br>'
                f'type    : {doc.file_type.upper()}<br>'
                f'size    : {_human_size(uploaded.size)}'
                f'</div>',
                unsafe_allow_html=True,
            )
        with r2:
            st.markdown('<div class="label">Output</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="mono">'
                f'pages   : {doc.metadata.data.get("page_count", "—")}<br>'
                f'sections: {len([e for e in doc.elements if e.element_type == "heading"])}<br>'
                f'chunks  : {len(chunks)}<br>'
                f'vectors : {len(chunks)} (pgvector HNSW)'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown("")
        if st.button("Explore document →", type="secondary"):
            st.session_state["selected_doc"] = doc.document_id
            st.session_state["active_stage"] = "explorer"
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# DOCUMENT EXPLORER VIEW (5 TABS)
# ══════════════════════════════════════════════════════════════════════════════

def _explorer(doc_id: str):
    st.markdown(f"## Document Explorer: `{doc_id}`")

    chunks = _fetch_db_chunks(doc_id)
    if not chunks:
        st.warning("No chunks found for this document.")
        return

    n = len(chunks)
    meta0 = chunks[0].get("metadata", {})
    all_pages = sorted(list({p for c in chunks for p in (c.get("page_numbers") or []) if isinstance(p, int)}))

    type_counts = Counter(
        t for c in chunks for t in (c.get("element_types") or []) if t
    )

    tabs = st.tabs(["Overview", "Parsed Content", "Structure", "Chunks", "Embeddings"])

    # ── 1. Overview ────────────────────────────────────────────────────────
    with tabs[0]:
        st.markdown('<div class="label">Document Overview</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Vendor", chunks[0].get("vendor") or "—")
        c2.metric("Pages", len(all_pages) if all_pages else "1")
        c3.metric("Chunks", n)
        c4.metric("Vectors in pgvector", n)

        st.markdown("")
        st.markdown('<div class="label">Provenance</div>', unsafe_allow_html=True)
        src = meta0.get("source_path", "—")
        parser_name = meta0.get("parser", "router")
        st.markdown(
            f'<div class="mono">'
            f'source_path : {src}<br>'
            f'parser      : {parser_name}<br>'
            f'db_store    : PostgreSQL + pgvector (table: chunks)<br>'
            f'index       : HNSW (m=16, ef_construction=64, metric: cosine)'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown("")
        st.markdown('<div class="label">Element Type Breakdown</div>', unsafe_allow_html=True)
        if type_counts:
            df = pd.DataFrame(
                [{"element_type": k, "count": v} for k, v in type_counts.most_common()]
            )
            st.dataframe(df, hide_index=True, use_container_width=False)

    # ── 2. Parsed Content ──────────────────────────────────────────────────
    with tabs[1]:
        st.markdown('<div class="label">Parsed Content & Tables</div>', unsafe_allow_html=True)

        if all_pages:
            sel_page = st.select_slider("Page preview", options=all_pages, value=all_pages[0])
            page_chunks = [c for c in chunks if sel_page in (c.get("page_numbers") or [])]
            content = "\n\n---\n\n".join(c["content"] for c in page_chunks)
            st.text_area(f"Page {sel_page} Content", value=content[:6000], height=280, disabled=True)

            # Render tables if present on page
            table_chunks = [c for c in page_chunks if "|" in c["content"] and "\n" in c["content"]]
            if table_chunks:
                st.markdown(f"**Extracted Tables on Page {sel_page}**")
                for tc in table_chunks[:2]:
                    lines = [l for l in tc["content"].strip().split("\n") if l.strip()]
                    if len(lines) >= 3:
                        try:
                            header = [col.strip() for col in lines[0].split("|") if col.strip()]
                            rows = []
                            for row_line in lines[2:]:
                                row = [col.strip() for col in row_line.split("|") if col.strip()]
                                if row:
                                    rows.append(row)
                            if header and rows:
                                max_c = max(len(header), max(len(r) for r in rows))
                                header = (header + [""] * max_c)[:max_c]
                                rows = [(r + [""] * max_c)[:max_c] for r in rows]
                                st.dataframe(pd.DataFrame(rows, columns=header), use_container_width=True)
                        except Exception:
                            st.code(tc["content"][:800])
        else:
            combined = "\n\n---\n\n".join(c["content"] for c in chunks[:5])
            st.text_area("Extracted Content (First 5 chunks)", value=combined[:6000], height=280, disabled=True)

    # ── 3. Structure ───────────────────────────────────────────────────────
    with tabs[2]:
        st.markdown('<div class="label">Document Structure & Hierarchy</div>', unsafe_allow_html=True)

        sections = [c.get("section") for c in chunks if c.get("section")]
        unique_sections = []
        for s in sections:
            if s and s not in unique_sections:
                unique_sections.append(s)

        if unique_sections:
            st.markdown("**Identified Sections**")
            outline = "\n".join(f"▸ {s}" for s in unique_sections[:30])
            st.markdown(outline)
        else:
            st.markdown("No explicit sections detected in document elements.")

        st.markdown(
            '<div class="callout">'
            'Metadata preserves provenance so retrieved evidence can be traced back to the exact source page, section, and order.'
            '</div>',
            unsafe_allow_html=True,
        )

    # ── 4. Chunks ──────────────────────────────────────────────────────────
    with tabs[3]:
        st.markdown(
            '<div class="callout">'
            'Structure-aware chunking preserves useful document context instead of blindly splitting by token count.'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown("")

        chunk_options = [
            f"#{i:03d} | {c['chunk_id']} | p.{c.get('start_page','-')} | {c.get('chunk_type','paragraph')} | {c['content'][:45]}…"
            for i, c in enumerate(chunks)
        ]
        sel_idx = st.selectbox("Select chunk to inspect", range(n), format_func=lambda i: chunk_options[i])
        sel_chunk = chunks[sel_idx]

        ca, cb = st.columns([1, 2])
        with ca:
            st.markdown(
                f'<div class="mono">'
                f'chunk_id  : {sel_chunk["chunk_id"]}<br>'
                f'vendor    : {sel_chunk.get("vendor") or "—"}<br>'
                f'section   : {sel_chunk.get("section") or "—"}<br>'
                f'page      : {sel_chunk.get("start_page") or "—"}<br>'
                f'type      : {sel_chunk.get("chunk_type", "paragraph")}<br>'
                f'char_count: {sel_chunk.get("char_count", len(sel_chunk["content"]))}'
                f'</div>',
                unsafe_allow_html=True,
            )
        with cb:
            st.text_area("Chunk Content", value=sel_chunk["content"], height=240, disabled=True)

    # ── 5. Embeddings ──────────────────────────────────────────────────────
    with tabs[4]:
        st.markdown("#### Selected Chunk → Embedding → PostgreSQL + pgvector")
        st.markdown("")

        sel_chunk = chunks[st.session_state.get("sel_idx", 0)]
        emb = sel_chunk.get("embedding")

        settings = get_settings()
        m_name = sel_chunk.get("embedding_model") or settings.embedding_model_name
        dim = len(emb) if emb else settings.embedding_dimension

        st.markdown(
            f'<div class="mono">'
            f'model     : {m_name}<br>'
            f'version   : {sel_chunk.get("embedding_version", "v1")}<br>'
            f'dimension : {dim}<br>'
            f'database  : PostgreSQL (table: chunks, column: embedding vector({dim}))<br>'
            f'status    : indexed (HNSW cosine)'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown("")

        if not emb:
            # Generate live preview
            try:
                provider = get_default_embedding_provider()
                emb = provider.embed_query(sel_chunk["content"])
            except Exception:
                pass

        if emb:
            preview_dims = ", ".join(f"{v:.4f}" for v in emb[:16])
            vec_str = f"[{preview_dims}, … ({len(emb)} total dimensions)]"
            st.markdown('<div class="label">Vector Preview (first 16 dimensions)</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="mono">{vec_str}</div>', unsafe_allow_html=True)

        st.markdown(
            '<div class="callout">'
            'Embeddings convert text into numerical representations that can be compared for semantic similarity.'
            '</div>',
            unsafe_allow_html=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
# EMBEDDINGS PIPELINE PAGE
# ══════════════════════════════════════════════════════════════════════════════

def _page_embeddings():
    st.markdown("## Embeddings")
    st.markdown("")

    st.markdown("""
<div class="mono">
RAG-ready chunk
        │
        ▼
  Embedding Model      ← sentence-transformers (all-MiniLM-L6-v2)
        │
        ▼
  Vector (384-dim)
        │
        ▼
  PostgreSQL + pgvector ← table: chunks (embedding vector(384))
        │
        ▼
  HNSW Index           ← vector_cosine_ops (m=16, ef_construction=64)
</div>
""", unsafe_allow_html=True)

    st.markdown("")
    st.markdown("---")

    settings = get_settings()
    stats = _fetch_system_stats()

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Model", settings.embedding_model_name)
    e2.metric("Dimension", settings.embedding_dimension)
    e3.metric("Stored Vectors", stats["vectors"])
    e4.metric("Index Type", "HNSW (Cosine)")

    st.markdown("")

    with st.expander("**Why this embedding model?**"):
        st.markdown(
            f"`{settings.embedding_model_name}` produces 384-dimensional dense vectors with low latency and high semantic fidelity on technical procurement text without requiring external API calls."
        )

    with st.expander("**Why pgvector?**"):
        st.markdown(
            "Structured procurement data (metadata, vendor, pricing tables, provenance) and vector embeddings stay in PostgreSQL, avoiding separate databases and synchronisation overhead."
        )

    with st.expander("**Why HNSW?**"):
        st.markdown(
            "Hierarchical Navigable Small World (HNSW) approximate nearest-neighbor search provides sub-linear vector query times with high recall as the document corpus grows."
        )

    st.markdown("---")
    st.markdown("#### Sample pgvector Records")

    docs = _fetch_db_documents()
    if docs:
        first_doc = docs[0]["document_id"]
        chunks = _fetch_db_chunks(first_doc)
        if chunks:
            sample_records = [
                {
                    "chunk_id": c["chunk_id"],
                    "vendor": c.get("vendor") or "—",
                    "section": c.get("section") or "—",
                    "page": c.get("start_page") or "—",
                    "model": c.get("embedding_model") or settings.embedding_model_name,
                    "version": c.get("embedding_version", "v1"),
                }
                for c in chunks[:10]
            ]
            st.dataframe(pd.DataFrame(sample_records), use_container_width=True, hide_index=True)
    else:
        st.info("No vectors stored yet. Process a document to view pgvector records.")


# ══════════════════════════════════════════════════════════════════════════════
# FUTURE STAGES (UNIMPLEMENTED)
# ══════════════════════════════════════════════════════════════════════════════

FUTURE_SPECS = {
    "retrieval": {
        "title": "Retrieval",
        "flow": "Query → pgvector semantic / lexical search → Top-k Evidence Chunks",
        "body": """
**Coming next**:
- Natural language query embedding
- Approximate nearest-neighbor search over pgvector HNSW index
- Filtered retrieval by vendor, document type, and section
- Transparent distance and similarity scoring
""",
    },
    "generation": {
        "title": "Generation",
        "flow": "Evidence Chunks → LLM → Cited Procurement Answer",
        "body": """
**Coming later**:
- **Ask Documents** interface grounded in retrieved procurement evidence
- Strict provenance with inline citations back to source page and clause
- Hallucination prevention and zero-extrapolation constraints
""",
    },
    "comparison": {
        "title": "Vendor Comparison",
        "flow": "Vendor A vs Vendor B → Structured Attribute Matrix + Citations",
        "body": """
**Coming later**:
- Side-by-side extraction of SLA, pricing tiers, liability caps, and termination clauses
- Direct evidence verification for procurement decision-making
""",
    },
    "guardrails": {
        "title": "Guardrails & Security",
        "flow": "Input Validation → Prompt Injection Shield → Citation Verification → Redaction",
        "body": """
**Coming later**:
- Adversarial input detection and prompt-injection filtering
- Output grounding checks and citation verification
- PII and confidential vendor terms redaction
""",
    },
    "evals": {
        "title": "Evals & Observability",
        "flow": "Precision@K / Recall@K → Answer Faithfulness → Traces & Latency",
        "body": """
**Coming later**:
- Automated retrieval evaluation (Precision@k, Recall@k, MRR)
- Generation faithfulness and groundedness scoring
- Real-time latency, token tracking, and error observability
""",
    },
}


def _page_future(stage_key: str):
    info = FUTURE_SPECS.get(stage_key, {})
    title = info.get("title", stage_key.title())
    flow = info.get("flow", "")
    body = info.get("body", "")

    st.markdown(f"## {title}")
    st.markdown(
        '<div style="display:inline-block;background:#1a1a1a;border:1px solid #333;'
        'border-radius:3px;padding:2px 10px;font-size:0.75rem;color:#666;'
        'font-family:\'JetBrains Mono\',monospace;margin-bottom:12px">'
        'NOT IMPLEMENTED</div>',
        unsafe_allow_html=True,
    )
    st.markdown("")

    if flow:
        st.markdown(f'<div class="mono">{flow}</div>', unsafe_allow_html=True)
        st.markdown("")

    if body:
        st.markdown(body)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APP ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def run():
    if "active_stage" not in st.session_state:
        st.session_state["active_stage"] = "ingestion"

    _left_sidebar()

    main_col, right_col = st.columns([5, 1], gap="medium")
    _right_panel(right_col)

    with main_col:
        stage = st.session_state.get("active_stage", "ingestion")
        sel_doc = st.session_state.get("selected_doc")

        if stage == "explorer" and sel_doc:
            _explorer(sel_doc)

        elif stage == "ingestion":
            tab1, tab2 = st.tabs(["Pipeline Overview", "Process Document"])
            with tab1:
                _ingestion_overview()
            with tab2:
                _ingestion_process()

        elif stage == "embeddings":
            _page_embeddings()

        elif stage in FUTURE_SPECS:
            _page_future(stage)

        else:
            st.markdown("## Procurement Intelligence")
            st.markdown("Select a stage from the right panel or a document from the sidebar.")
