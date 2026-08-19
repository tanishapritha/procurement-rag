"""Procurement Intelligence — Streamlit UI (v3).

Layout:
  LEFT sidebar  → Documents (list + real system stats)
  RIGHT panel   → AI Pipeline stage selector (Ingestion, Embeddings, Retrieval, Generation, etc.)
  CENTER        → Main Content / Stage Viewport / Document Explorer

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

# ── Project root on path ───────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.generation import GroundedGenerator, generate_grounded_answer
from app.ingestion import ingest_and_chunk_document
from app.reranking import CrossEncoderReranker, rerank_candidates
from app.retrieval import (
    DenseRetriever,
    HybridRetriever,
    LexicalRetriever,
    RetrievalFilter,
    RetrievalMethod,
    RetrievalResult,
)
from app.vector_store import (
    DEFAULT_COLLECTION_NAME,
    add_chunks,
    get_embedding_function,
    get_vector_store,
)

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

/* Status dots */
.ok   { color: #4caf50; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; }
.dim  { color: #555;    font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; }
.next { color: #5b7bbd; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; }

/* Callout box */
.callout { background: #0d1117; border-left: 3px solid #2d5a2d;
           padding: 10px 14px; font-size: 0.82rem; color: #8b949e;
           border-radius: 0 4px 4px 0; margin: 10px 0; }

/* Method Badges */
.badge-dense   { background: #1e3a5f; color: #93c5fd; padding: 2px 6px; border-radius: 3px; font-size: 0.7rem; font-family: monospace; }
.badge-lexical { background: #3b2a1a; color: #fde047; padding: 2px 6px; border-radius: 3px; font-size: 0.7rem; font-family: monospace; }
.badge-hybrid  { background: #1a3a2a; color: #86efac; padding: 2px 6px; border-radius: 3px; font-size: 0.7rem; font-family: monospace; }

/* Right panel */
.rpanel { border-left: 1px solid #21262d; padding-left: 16px; }
.rpanel-title { font-size: 0.7rem; letter-spacing: 0.14em; text-transform: uppercase;
                color: #666; font-weight: 600; margin-bottom: 10px; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Backend helpers (Persistent ChromaDB Store)
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def _collection():
    try:
        return get_vector_store()
    except Exception:
        return None


def _refresh_collection():
    """Clear cache to reload updated stats."""
    _collection.clear()


def _stats() -> dict[str, int]:
    col = _collection()
    if col is None:
        return {"docs": 0, "chunks": 0, "vectors": 0, "vendors": 0}
    count = col.count()
    doc_ids: set[str] = set()
    if count > 0:
        try:
            r = col.get(include=["metadatas"])
            for m in r.get("metadatas", []):
                if m and m.get("document_id"):
                    doc_ids.add(m["document_id"])
        except Exception:
            pass
    return {"docs": len(doc_ids), "chunks": count, "vectors": count, "vendors": len(doc_ids)}


def _all_doc_ids() -> list[str]:
    col = _collection()
    if col is None or col.count() == 0:
        return []
    try:
        r = col.get(include=["metadatas"])
        ids = sorted({
            m["document_id"]
            for m in r.get("metadatas", [])
            if m and m.get("document_id")
        })
        return ids
    except Exception:
        return []


def _doc_chunks(doc_id: str) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """Return (ids, texts, metadatas) for a given document."""
    col = _collection()
    if col is None:
        return [], [], []
    try:
        r = col.get(
            where={"document_id": doc_id},
            include=["documents", "metadatas"],
        )
        return r.get("ids", []), r.get("documents", []), r.get("metadatas", [])
    except Exception:
        return [], [], []


def _human_size(b: int) -> str:
    if b < 1024:
        return f"{b} B"
    elif b < 1024 ** 2:
        return f"{b/1024:.1f} KB"
    return f"{b/1024**2:.1f} MB"


# ══════════════════════════════════════════════════════════════════════════════
# LEFT SIDEBAR — Documents & System Stats
# ══════════════════════════════════════════════════════════════════════════════

def _left_sidebar():
    with st.sidebar:
        st.markdown("### ◆ Procurement Intelligence")
        st.markdown("---")

        # ── Document list ──────────────────────────────────────────────────
        st.markdown('<div class="label">Explore Documents</div>', unsafe_allow_html=True)

        doc_ids = _all_doc_ids()
        if not doc_ids:
            st.markdown(
                '<div class="dim">No documents indexed yet.<br>Process a document first.</div>',
                unsafe_allow_html=True,
            )
        else:
            for did in doc_ids:
                active = st.session_state.get("selected_doc") == did
                label = f"{'▸ ' if active else '  '}{did}"
                if st.button(label, key=f"doc_btn_{did}", use_container_width=True):
                    st.session_state["selected_doc"] = did
                    st.session_state["active_stage"] = "explorer"
                    st.rerun()

        st.markdown("---")

        # ── System Stats ───────────────────────────────────────────────────
        st.markdown('<div class="label">System</div>', unsafe_allow_html=True)
        s = _stats()
        col1, col2 = st.columns(2)
        col1.metric("Documents", s["docs"])
        col2.metric("Chunks", s["chunks"])
        col1.metric("Vectors", s["vectors"])
        col2.metric("Vendors", s["vendors"])

        st.markdown("---")

        # ── Config Status ──────────────────────────────────────────────────
        settings = get_settings()
        st.markdown('<div class="label">Config</div>', unsafe_allow_html=True)
        lp_ok = settings.is_llamaparse_configured
        st.markdown(
            f'<div class="{"ok" if lp_ok else "dim"}">{"●" if lp_ok else "○"} LlamaParse</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="ok">● ChromaDB (local)</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="ok">● {settings.embedding_model_name}</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# RIGHT PANEL — AI Pipeline Stage Selector
# ══════════════════════════════════════════════════════════════════════════════

STAGES = [
    ("ingestion", "Ingestion", True),
    ("embeddings", "Embeddings", True),
    ("retrieval", "Retrieval", True),
    ("generation", "Generation", True),
    ("comparison", "Comparison", False),
    ("guardrails", "Guardrails", False),
    ("evals", "Evals + Obs", False),
]


def _right_panel(right_col):
    with right_col:
        st.markdown(
            '<div class="rpanel"><div class="rpanel-title">AI Pipeline</div>',
            unsafe_allow_html=True,
        )
        active = st.session_state.get("active_stage", "ingestion")

        for key, label, done in STAGES:
            icon = "✓" if done else "○"
            is_sel = active == key
            btn_label = f"{'▸ ' if is_sel else ''}{icon}  {label}"

            if st.button(
                btn_label,
                key=f"stage_{key}",
                use_container_width=True,
                type="primary" if is_sel else "secondary",
            ):
                st.session_state["active_stage"] = key
                st.session_state.pop("selected_doc", None)
                st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# INGESTION — Overview & Process Document Tabs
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
         Parsing          ← extract usable content from any file type
            │
            ▼
         Structure        ← preserve sections, clauses, tables, pages
            │
            ▼
         Metadata         ← tag every element with vendor / page / section context
            │
            ▼
         Chunking         ← group elements into meaningful retrieval units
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
            "app/parsers/ → PDFParser, DOCXParser, XLSXParser, CSVParser, ImageParser, ZIPParser",
            "LlamaParse converts raw files into Markdown, preserving tables and OCR content from scanned pages. Local parsers handle spreadsheets and documents with zip-slip security.",
        ),
        (
            "Structure",
            "app/models.py → DocumentElement, ElementType",
            "The output is split into typed blocks: heading, paragraph, list, table. Each block becomes a DocumentElement with an element_id, type, order, and page_number.",
        ),
        (
            "Metadata",
            "app/models.py → Document, DocumentMetadata",
            "Every element carries provenance: source_path, parser, page_number, element_id, ingested_at, page_count. This metadata flows through to every downstream chunk.",
        ),
        (
            "Chunking",
            "app/chunking.py → chunk_document()",
            "Elements are grouped into retrieval-ready Chunks (≤1,200 chars). Tables are never split mid-row. Headings stay attached to their content. Page ranges are preserved on every chunk.",
        ),
    ]

    for name, code_ref, desc in steps:
        with st.expander(f"**{name}**"):
            st.markdown(desc)
            st.markdown(f'<div class="mono">{code_ref}</div>', unsafe_allow_html=True)


def _ingestion_process():
    st.markdown("## Process Document")
    st.markdown("_Upload a procurement document and walk it through the full pipeline._")
    st.markdown("")

    uploaded = st.file_uploader(
        "Drop procurement document",
        type=["pdf", "docx", "xlsx", "csv", "jpg", "jpeg", "png", "zip"],
        label_visibility="collapsed",
    )

    if uploaded:
        ext = Path(uploaded.name).suffix.lower().lstrip(".")
        c1, c2, c3 = st.columns(3)
        c1.markdown(f"**File** `{uploaded.name}`")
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

            t1 = time.time()
            n_indexed = add_chunks(chunks)
            embed_time = round(time.time() - t1, 2)
            _refresh_collection()

            show_status([
                '<span class="ok">✓ Ingestion</span>',
                f'<span class="ok">✓ Parsing &nbsp;&nbsp;&nbsp; ({parse_time}s)</span>',
                f'<span class="ok">✓ Structure &nbsp; ({len(doc.elements)} elements)</span>',
                '<span class="ok">✓ Metadata &nbsp;&nbsp; (provenance enriched)</span>',
                f'<span class="ok">✓ Chunking &nbsp;&nbsp; ({len(chunks)} chunks)</span>',
                f'<span class="ok">✓ Embedding &nbsp; ({embed_time}s · all-MiniLM-L6-v2)</span>',
                f'<span class="ok">✓ Vector Index ({n_indexed} chunks in ChromaDB)</span>',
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
                f'elements: {len(doc.elements)}<br>'
                f'chunks  : {len(chunks)}<br>'
                f'vectors : {n_indexed} (ChromaDB HNSW)'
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

    chunk_ids, chunk_texts, chunk_metas = _doc_chunks(doc_id)
    if not chunk_ids:
        st.warning("No chunks found for this document.")
        return

    n = len(chunk_ids)
    meta0 = chunk_metas[0] if chunk_metas else {}

    all_pages: set[int] = set()
    type_counts: Counter = Counter()
    for m in chunk_metas:
        for p in (m.get("page_numbers") or "").split(","):
            if p.strip().isdigit():
                all_pages.add(int(p))
        for t in (m.get("element_types") or "").split(","):
            if t.strip():
                type_counts[t.strip()] += 1

    tabs = st.tabs(["Overview", "Parsed Content", "Structure", "Chunks", "Embeddings"])

    # ── 1. Overview ────────────────────────────────────────────────────────
    with tabs[0]:
        st.markdown('<div class="label">Document Overview</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Chunks", n)
        c2.metric("Pages", len(all_pages) if all_pages else "—")
        c3.metric("Parser", meta0.get("parser", "llamaparse"))
        c4.metric("Vectors in ChromaDB", n)

        st.markdown("")
        st.markdown('<div class="label">Source Provenance</div>', unsafe_allow_html=True)
        src = meta0.get("source_path", "—")
        st.markdown(
            f'<div class="mono">'
            f'source_path : {src}<br>'
            f'parser      : {meta0.get("parser", "llamaparse")}<br>'
            f'vector_store: ChromaDB (collection: procurement_chunks)<br>'
            f'index_metric: Cosine Distance'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown("")
        st.markdown('<div class="label">Element Types Breakdown</div>', unsafe_allow_html=True)
        if type_counts:
            df = pd.DataFrame(
                [{"type": k, "count": v} for k, v in type_counts.most_common()]
            )
            st.dataframe(df, hide_index=True, use_container_width=False)

    # ── 2. Parsed Content ──────────────────────────────────────────────────
    with tabs[1]:
        st.markdown('<div class="label">Parsed Content & Tables</div>', unsafe_allow_html=True)

        page_to_chunks: dict[int, list[tuple[str, str]]] = {}
        for cid, ctxt, cmeta in zip(chunk_ids, chunk_texts, chunk_metas):
            for p in (cmeta.get("page_numbers") or "").split(","):
                if p.strip().isdigit():
                    pg = int(p)
                    page_to_chunks.setdefault(pg, []).append((cid, ctxt))

        if page_to_chunks:
            pages_sorted = sorted(page_to_chunks.keys())
            sel_page = st.select_slider("Page", options=pages_sorted, value=pages_sorted[0])
            page_chunks = page_to_chunks[sel_page]
            combined = "\n\n---\n\n".join(txt for _, txt in page_chunks[:6])
            st.text_area(f"Page {sel_page} content", value=combined[:5000], height=300, disabled=True)

            table_chunks = [(cid, txt) for cid, txt in page_chunks if "|" in txt and "\n" in txt]
            if table_chunks:
                st.markdown(f"**{len(table_chunks)} table(s) on page {sel_page}**")
                for cid, txt in table_chunks[:2]:
                    lines = [l for l in txt.strip().split("\n") if l.strip()]
                    if len(lines) >= 3:
                        try:
                            header = [c.strip() for c in lines[0].split("|") if c.strip()]
                            rows = []
                            for row_line in lines[2:]:
                                row = [c.strip() for c in row_line.split("|") if c.strip()]
                                if row:
                                    rows.append(row)
                            if header and rows:
                                mc = max(len(header), max((len(r) for r in rows), default=0))
                                header = (header + [""] * mc)[:mc]
                                rows = [(r + [""] * mc)[:mc] for r in rows]
                                st.dataframe(pd.DataFrame(rows, columns=header), use_container_width=True)
                        except Exception:
                            st.code(txt[:600])
        else:
            combined = "\n\n---\n\n".join(chunk_texts[:3])
            st.text_area("Content preview (first 3 chunks)", value=combined[:5000], height=300, disabled=True)

    # ── 3. Structure ───────────────────────────────────────────────────────
    with tabs[2]:
        st.markdown('<div class="label">Document Structure & Hierarchy</div>', unsafe_allow_html=True)

        heading_chunks = [
            (cid, txt, cmeta)
            for cid, txt, cmeta in zip(chunk_ids, chunk_texts, chunk_metas)
            if "heading" in (cmeta.get("element_types") or "")
        ]

        if heading_chunks:
            st.markdown("**Outline** (Extracted Headings)")
            outline_lines = []
            for _, txt, _ in heading_chunks[:40]:
                first_line = txt.split("\n")[0].strip()
                depth = len(first_line) - len(first_line.lstrip("#"))
                indent = "  " * max(0, depth - 1)
                clean = first_line.lstrip("#").strip()[:90]
                outline_lines.append(f"{indent}{'▸' if depth <= 1 else '·'} {clean}")
            st.markdown("\n".join(outline_lines))
        else:
            st.markdown("No explicit heading elements found in this document.")

        st.markdown(
            '<div class="callout">'
            'Metadata preserves provenance so every retrieved chunk can be traced back to its exact source: document, page, section, and element order.'
            '</div>',
            unsafe_allow_html=True,
        )

    # ── 4. Chunks ──────────────────────────────────────────────────────────
    with tabs[3]:
        st.markdown(
            '<div class="callout">'
            'Structure-aware chunking preserves document context — tables stay intact, headings stay attached to their content — instead of blindly splitting by token count.'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown("")

        chunk_labels = [
            f"#{i:03d} | p.{chunk_metas[i].get('start_page','-')}–{chunk_metas[i].get('end_page','-')} | {(chunk_metas[i].get('element_types') or '?').split(',')[0]} | {chunk_texts[i][:50]}…"
            for i in range(n)
        ]
        sel = st.selectbox("Select chunk", range(n), format_func=lambda i: chunk_labels[i], key="explorer_chunk_sel")

        sel_meta = chunk_metas[sel]
        sel_text = chunk_texts[sel]

        ca, cb = st.columns([1, 2])
        with ca:
            st.markdown(
                f'<div class="mono">'
                f'chunk_id : {chunk_ids[sel]}<br>'
                f'pages    : {sel_meta.get("page_numbers", "—")}<br>'
                f'types    : {sel_meta.get("element_types", "—")}<br>'
                f'chars    : {sel_meta.get("char_count", len(sel_text))}<br>'
                f'parser   : {sel_meta.get("parser", "llamaparse")}'
                f'</div>',
                unsafe_allow_html=True,
            )
        with cb:
            st.text_area("Content", value=sel_text, height=240, disabled=True)

    # ── 5. Embeddings ──────────────────────────────────────────────────────
    with tabs[4]:
        st.markdown("#### Chunk → Embedding → ChromaDB")
        st.markdown("")

        sel_text_emb = chunk_texts[st.session_state.get("explorer_chunk_sel", 0)]

        st.markdown(
            f'<div class="mono">'
            f'model     : all-MiniLM-L6-v2<br>'
            f'dimensions: 384<br>'
            f'index     : ChromaDB · HNSW · cosine<br>'
            f'status    : indexed'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown("")

        with st.spinner("Computing embedding vector preview…"):
            try:
                fn = get_embedding_function()
                vec = fn([sel_text_emb])[0]
                vec_str = "[" + ", ".join(f"{v:.4f}" for v in vec[:16]) + f", … ({len(vec)} total dims)]"
                st.markdown('<div class="label">Vector Preview (first 16 of 384 dimensions)</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="mono">{vec_str}</div>', unsafe_allow_html=True)
            except Exception as exc:
                st.warning(f"Could not generate embedding: {exc}")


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
  all-MiniLM-L6-v2     ← local sentence-transformers (384 dimensions)
        │
        ▼
  ChromaDB (local)      ← persistent on-disk HNSW index (cosine distance)
        │
        ▼
  HNSW index
</div>
""", unsafe_allow_html=True)

    st.markdown("")
    st.markdown("---")

    s = _stats()
    e1, e2, e3 = st.columns(3)
    e1.metric("Model", "all-MiniLM-L6-v2")
    e2.metric("Dimensions", 384)
    e3.metric("Indexed Vectors", s["vectors"])

    st.markdown("")

    explanations = [
        (
            "Why all-MiniLM-L6-v2?",
            "Fast, compact, and highly accurate for semantic similarity across English technical and legal procurement text. Runs locally with zero API cost.",
        ),
        (
            "Why ChromaDB with HNSW?",
            "Provides an embedded vector store with Hierarchical Navigable Small World (HNSW) indexing for sub-linear approximate nearest-neighbor search.",
        ),
    ]
    for title, body in explanations:
        with st.expander(f"**{title}**"):
            st.markdown(body)

    st.markdown("---")
    st.markdown("#### Sample Index Records")
    col = _collection()
    if col and col.count() > 0:
        try:
            r = col.get(limit=min(10, col.count()), include=["metadatas"])
            rows = [
                {
                    "chunk_id": mid,
                    "document_id": m.get("document_id", ""),
                    "pages": m.get("page_numbers", ""),
                    "types": (m.get("element_types") or "").split(",")[0],
                    "chars": m.get("char_count", ""),
                }
                for mid, m in zip(r["ids"], r["metadatas"])
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        except Exception as exc:
            st.warning(f"Could not fetch index sample: {exc}")


# ══════════════════════════════════════════════════════════════════════════════
# RETRIEVAL PAGE (STEP 4 + STEP 5 + STEP 6)
# ══════════════════════════════════════════════════════════════════════════════

def _page_retrieval():
    st.markdown("## Retrieval Engineering & Hybrid Search")
    st.markdown("")

    tab1, tab2 = st.tabs(["Retrieval Overview", "Try Retrieval"])

    # ── Tab 1: Overview ────────────────────────────────────────────────────
    with tab1:
        st.markdown("""
<div class="mono">
                  User Query
                      │
        ┌─────────────┴─────────────┐
        ▼                           ▼
  Dense Retrieval             Lexical Search
 (vector semantic match)     (BM25 exact keywords)
        │                           │
        └─────────────┬─────────────┘
                      ▼
            Hybrid Candidates (RRF)
                      │
                      ▼
             Cross-Encoder Reranker
                      │
                      ▼
             Final Top-K Evidence
</div>
""", unsafe_allow_html=True)

        st.markdown("")
        st.markdown("---")

        re_steps = [
            (
                "Dense Search (Semantic Meaning)",
                "Embeds user queries using sentence-transformers (all-MiniLM-L6-v2) and searches vector space using cosine distance. Excels at conceptual questions where exact wording differs from the source document.",
            ),
            (
                "Lexical Search (Exact Terms & Values)",
                "BM25 Okapi search over indexed tokens. Vital for procurement queries containing contract numbers (e.g. 693JJ926R000007), clause IDs (e.g. F.3), SLA numbers, dates, and vendor names.",
            ),
            (
                "Reciprocal Rank Fusion (RRF)",
                "Fuses candidate rankings without relying on incomparable raw scores: score(d) = sum( weight / (k + rank) ). Exposes which method contributed each result.",
            ),
            (
                "Cross-Encoder Reranking",
                "Deep query-document interaction scoring over candidate set (Top-15). Re-orders candidates with high cross-attention precision before passing to generation.",
            ),
        ]
        for name, desc in re_steps:
            with st.expander(f"**{name}**"):
                st.markdown(desc)

    # ── Tab 2: Try Retrieval ───────────────────────────────────────────────
    with tab2:
        st.markdown("#### Test Multi-Stage Procurement Retrieval")

        q_input = st.text_input(
            "Search Query",
            value="What are the performance milestones and deliverables for the smartphone app?",
            placeholder="e.g. What is the period of performance for this contract?",
        )

        with st.expander("⚙️ Retrieval Parameters & Filters", expanded=False):
            f_col1, f_col2, f_col3 = st.columns(3)
            with f_col1:
                top_k = st.slider("Top-K Results", min_value=1, max_value=15, value=5)
            with f_col2:
                doc_filter = st.selectbox("Document Filter", ["All Documents"] + _all_doc_ids())
            with f_col3:
                use_reranker = st.checkbox("Enable Cross-Encoder Reranker", value=True)

        if st.button("🔍 Run Retrieval", type="primary"):
            if not q_input.strip():
                st.warning("Please enter a search query.")
                return

            filter_obj = RetrievalFilter(
                document_id=doc_filter if doc_filter != "All Documents" else None
            )

            with st.spinner("Executing Dense, Lexical, and Hybrid retrieval..."):
                dense_retriever = DenseRetriever()
                lexical_retriever = LexicalRetriever()
                hybrid_retriever = HybridRetriever(
                    dense_retriever=dense_retriever, lexical_retriever=lexical_retriever
                )

                t0 = time.perf_counter()
                dense_results = dense_retriever.retrieve(q_input, top_k=top_k, filters=filter_obj)
                lexical_results = lexical_retriever.retrieve(q_input, top_k=top_k, filters=filter_obj)
                hybrid_results = hybrid_retriever.retrieve(q_input, top_k=top_k, filters=filter_obj)

                if use_reranker:
                    reranked_results = rerank_candidates(q_input, candidates=hybrid_results, top_k=top_k)
                else:
                    reranked_results = []

                latency_total_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            st.markdown(f"⏱️ **Total Retrieval Latency**: `{latency_total_ms} ms`")
            st.markdown("")

            # Comparison Tabs for results
            res_tab1, res_tab2, res_tab3, res_tab4 = st.tabs(
                [
                    f"🏆 Final Reranked ({len(reranked_results)})" if use_reranker else "🏆 Hybrid (RRF)",
                    f"🔀 Hybrid Candidates ({len(hybrid_results)})",
                    f"🧠 Dense Vector ({len(dense_results)})",
                    f"🔤 Lexical BM25 ({len(lexical_results)})",
                ]
            )

            # Display Reranked / Final
            with res_tab1:
                display_items = reranked_results if use_reranker else hybrid_results
                if not display_items:
                    st.info("No results found.")
                else:
                    for item in display_items:
                        res = item.result if isinstance(item, Any) and hasattr(item, "result") else item
                        score_label = f"Rerank Score: **{item.rerank_score}** (Initial Rank: #{item.initial_rank})" if hasattr(item, "rerank_score") else f"RRF Score: **{res.score}**"
                        rank_num = item.final_rank if hasattr(item, "final_rank") else res.rank

                        st.markdown(
                            f"**#{rank_num}** &nbsp;|&nbsp; `{res.chunk_id}` &nbsp;|&nbsp; {score_label} &nbsp;|&nbsp; "
                            f"Page: `{res.start_page}` &nbsp;|&nbsp; Section: `{res.section or '—'}`"
                        )
                        with st.expander("Inspect Chunk Content"):
                            st.text_area("Text", value=res.content, height=140, disabled=True, key=f"rk_{res.chunk_id}")
                        st.markdown("---")

            # Display Hybrid
            with res_tab2:
                for r in hybrid_results:
                    contrib = r.provenance.get("contributing_methods", [])
                    badge = " + ".join(contrib) if contrib else r.retrieval_method
                    st.markdown(
                        f"**#{r.rank}** &nbsp;|&nbsp; `{r.chunk_id}` &nbsp;|&nbsp; RRF: **{r.score}** &nbsp;|&nbsp; "
                        f"Methods: `{badge}` &nbsp;|&nbsp; Page: `{r.start_page}`"
                    )
                    with st.expander("Inspect Content"):
                        st.text_area("Text", value=r.content, height=120, disabled=True, key=f"hy_{r.chunk_id}")
                    st.markdown("---")

            # Display Dense
            with res_tab3:
                for r in dense_results:
                    st.markdown(
                        f"**#{r.rank}** &nbsp;|&nbsp; `{r.chunk_id}` &nbsp;|&nbsp; Cosine Dist: `{r.distance}` (Sim: **{r.score}**) &nbsp;|&nbsp; Page: `{r.start_page}`"
                    )
                    with st.expander("Inspect Content"):
                        st.text_area("Text", value=r.content, height=120, disabled=True, key=f"dn_{r.chunk_id}")
                    st.markdown("---")

            # Display Lexical
            with res_tab4:
                if not lexical_results:
                    st.info("No exact keyword matches found for this query.")
                for r in lexical_results:
                    raw_bm = r.provenance.get("raw_bm25_score", r.score)
                    st.markdown(
                        f"**#{r.rank}** &nbsp;|&nbsp; `{r.chunk_id}` &nbsp;|&nbsp; BM25 Score: **{raw_bm}** &nbsp;|&nbsp; Page: `{r.start_page}`"
                    )
                    with st.expander("Inspect Content"):
                        st.text_area("Text", value=r.content, height=120, disabled=True, key=f"lx_{r.chunk_id}")
                    st.markdown("---")


# ══════════════════════════════════════════════════════════════════════════════
# GENERATION PAGE (STEP 7: GROUNDED GENERATION & CITATIONS)
# ══════════════════════════════════════════════════════════════════════════════

def _page_generation():
    st.markdown("## Grounded Answer Generation")
    st.markdown("")

    tab1, tab2 = st.tabs(["How it works", "Ask Documents"])

    # ── Tab 1: How It Works ────────────────────────────────────────────────
    with tab1:
        st.markdown("""
<div class="mono">
User Question
      │
      ▼
Hybrid Retrieval + Reranker (Top Evidence Chunks)
      │
      ▼
LLM / Grounded Synthesizer (Strict System Guardrails)
      │
      ▼
Grounded Answer + Verifiable Chunk Citations
</div>
""", unsafe_allow_html=True)

        st.markdown("")
        st.markdown("---")

        gen_principles = [
            (
                "Zero-Hallucination Guardrail",
                "The synthesizer is strictly restricted to facts in the provided evidence chunks. If documents lack sufficient information, it returns an explicit insufficient-evidence status.",
            ),
            (
                "Direct Provenance Citations",
                "Every factual claim links directly to its source chunk ID, document, page, and section. Citations are verifiable and clickable in the UI.",
            ),
            (
                "Preservation of Critical Values",
                "Prices, contract periods, SLA commitments, penalty percentages, and milestone dates are preserved exactly without paraphrasing risk.",
            ),
        ]
        for name, desc in gen_principles:
            with st.expander(f"**{name}**"):
                st.markdown(desc)

    # ── Tab 2: Ask Documents ───────────────────────────────────────────────
    with tab2:
        st.markdown("#### Ask Questions Grounded in Ingested Procurement Documents")

        question = st.text_input(
            "Procurement Question",
            value="What is the period of performance for this contract?",
            placeholder="e.g. What are the key technical deliverables?",
        )

        c_btn, c_opt = st.columns([1, 3])
        with c_btn:
            ask = st.button("✨ Generate Grounded Answer", type="primary")

        if ask:
            if not question.strip():
                st.warning("Please enter a question.")
                return

            with st.spinner("Retrieving evidence, reranking, and synthesizing answer..."):
                # 1. Retrieve candidates
                hybrid_retriever = HybridRetriever()
                candidates = hybrid_retriever.retrieve(question, top_k=10)

                if not candidates:
                    st.warning("No relevant evidence found in the vector index.")
                    return

                # 2. Rerank candidates
                reranked = rerank_candidates(question, candidates=candidates, top_k=5)

                # 3. Grounded generation
                grounded_ans = generate_grounded_answer(question=question, evidence=reranked)

            st.markdown("---")
            st.markdown("### 📝 Grounded Answer")

            # Status pill
            if grounded_ans.confidence_status == "grounded":
                st.markdown('<span class="badge-hybrid">✓ Grounded in Evidence</span>', unsafe_allow_html=True)
            elif grounded_ans.confidence_status == "insufficient_evidence":
                st.markdown('<span style="background:#451a1a;color:#fca5a5;padding:2px 8px;border-radius:4px;font-size:0.75rem;font-family:monospace;">⚠ Insufficient Evidence in Documents</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="badge-lexical">Partial Evidence</span>', unsafe_allow_html=True)

            st.markdown("")
            st.markdown(f"**{grounded_ans.answer}**")
            st.markdown("")
            st.caption(f"Model: `{grounded_ans.model_name}` | Latency: `{grounded_ans.latency_ms} ms`")

            # Sources Breakdown
            st.markdown("---")
            st.markdown(f"### 📚 Sources Used ({len(grounded_ans.citations)})")

            if not grounded_ans.citations:
                st.markdown("_No specific source chunks cited._")
            else:
                for idx, cit in enumerate(grounded_ans.citations, start=1):
                    with st.expander(f"Source #{idx} · Chunk `{cit.chunk_id}` · Page `{cit.page}` · Doc `{cit.document}`"):
                        st.markdown(f"**Section**: `{cit.section or '—'}`")
                        st.markdown(f"**Vendor**: `{cit.vendor or '—'}`")
                        st.markdown("**Evidence Snippet:**")
                        st.markdown(f"> {cit.snippet}")


# ══════════════════════════════════════════════════════════════════════════════
# FUTURE STAGES (UNIMPLEMENTED)
# ══════════════════════════════════════════════════════════════════════════════

FUTURE_DESCRIPTIONS = {
    "comparison": {
        "title": "Vendor Comparison",
        "flow": "Vendor A vs Vendor B → structured attributes + evidence",
        "body": """
When implemented, this stage will:

- Extract structured attributes from each vendor's documents (price, SLA, terms, risk clauses)
- Display a side-by-side comparison table with source evidence
- Surface differences that matter for procurement decisions
""",
    },
    "guardrails": {
        "title": "Guardrails & Security",
        "flow": "Input → validation → output → citation check → response",
        "body": """
When implemented:

- Input validation: detect prompt injection, off-topic queries, adversarial inputs
- Output validation: verify citations exist, block hallucinated answers
- Security controls: PII detection, data-access scoping per document set
- Audit trail: every rejected or modified response is logged
""",
    },
    "evals": {
        "title": "Evals + Observability",
        "flow": "Traces · metrics · failures · latency · answer quality",
        "body": """
When implemented:

**Retrieval evals**: precision@k, recall@k, MRR against a labelled procurement test set
**Generation evals**: faithfulness, answer relevance, citation accuracy
**Observability**: per-request latency, token usage, failure rate, retrieval hit/miss traces
""",
    },
}


def _page_future(key: str):
    info = FUTURE_DESCRIPTIONS.get(key, {})
    title = info.get("title", key.title())
    flow = info.get("flow", "")
    body = info.get("body", "")

    st.markdown(f"## {title}")
    st.markdown(
        '<div style="display:inline-block;background:#1a1a1a;border:1px solid #333;'
        'border-radius:3px;padding:2px 10px;font-size:0.75rem;color:#555;'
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

        elif stage == "retrieval":
            _page_retrieval()

        elif stage == "generation":
            _page_generation()

        elif stage in FUTURE_DESCRIPTIONS:
            _page_future(stage)

        else:
            st.markdown("## Procurement Intelligence")
            st.markdown("Select a stage from the right panel or a document from the sidebar.")
