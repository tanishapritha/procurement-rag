"""Procurement Intelligence — Streamlit UI (v2).

Layout:
  LEFT sidebar  → Documents (list + system stats)
  RIGHT column  → AI Pipeline stage selector
  CENTER        → Stage content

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

import streamlit as st

# ── Project root on path ───────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.vector_store import DEFAULT_COLLECTION_NAME, get_vector_store

# ══════════════════════════════════════════════════════════════════════════════
# Page config
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Procurement Intelligence",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# CSS
# ══════════════════════════════════════════════════════════════════════════════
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
         color: #555; font-weight: 600; margin-bottom: 6px; }

/* Status dots */
.ok   { color: #4caf50; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; }
.dim  { color: #444;    font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; }
.next { color: #5b7bbd; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; }

/* Pipeline stage button area */
.stage-active { background: #1a2e1a; border-left: 3px solid #4caf50;
                padding: 6px 10px; border-radius: 0 4px 4px 0; margin: 2px 0; }
.stage-future { background: #111; border-left: 3px solid #2a2a2a;
                padding: 6px 10px; border-radius: 0 4px 4px 0; margin: 2px 0;
                color: #444; }

/* Explanation callout */
.callout { background: #0d1117; border-left: 3px solid #2d5a2d;
           padding: 10px 14px; font-size: 0.82rem; color: #8b949e;
           border-radius: 0 4px 4px 0; margin: 10px 0; }

/* Flow diagram */
.flow { font-family: 'JetBrains Mono', monospace; font-size: 0.78rem;
        color: #8b949e; line-height: 2; }
.flow-step { color: #c9d1d9; }
.flow-done { color: #4caf50; }

/* Chunk card */
.chunk-meta { font-size: 0.72rem; color: #555;
              font-family: 'JetBrains Mono', monospace; }

/* Right panel */
.rpanel { border-left: 1px solid #21262d; padding-left: 16px; }
.rpanel-title { font-size: 0.7rem; letter-spacing: 0.14em; text-transform: uppercase;
                color: #555; font-weight: 600; margin-bottom: 10px; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# Backend helpers
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def _collection():
    try:
        return get_vector_store()
    except Exception:
        return None


def _refresh_collection():
    """Clear the resource cache so stats reload after a new document is processed."""
    _collection.clear()


def _stats() -> dict:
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


def _doc_chunks(doc_id: str) -> tuple[list, list, list]:
    """Return (ids, texts, metadatas) for a document."""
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
    if b < 1024:        return f"{b} B"
    if b < 1024 ** 2:   return f"{b/1024:.1f} KB"
    return f"{b/1024**2:.1f} MB"


# ══════════════════════════════════════════════════════════════════════════════
# LEFT SIDEBAR — Documents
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

        # ── System stats ───────────────────────────────────────────────────
        st.markdown('<div class="label">System</div>', unsafe_allow_html=True)
        s = _stats()
        col1, col2 = st.columns(2)
        col1.metric("Documents", s["docs"])
        col2.metric("Chunks",    s["chunks"])
        col1.metric("Vectors",   s["vectors"])
        col2.metric("Vendors",   s["vendors"])

        st.markdown("---")

        # ── Config status ──────────────────────────────────────────────────
        settings = get_settings()
        st.markdown('<div class="label">Config</div>', unsafe_allow_html=True)
        lp_ok = settings.is_llamaparse_configured
        st.markdown(
            f'<div class="{"ok" if lp_ok else "dim"}">{"●" if lp_ok else "○"} LlamaParse</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="ok">● ChromaDB (local)</div>', unsafe_allow_html=True)
        st.markdown('<div class="ok">● all-MiniLM-L6-v2</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# RIGHT PANEL — AI Pipeline
# ══════════════════════════════════════════════════════════════════════════════

STAGES = [
    ("ingestion",   "Ingestion",     True),
    ("embeddings",  "Embeddings",    True),
    ("retrieval",   "Retrieval",     False),
    ("generation",  "Generation",    False),
    ("comparison",  "Comparison",    False),
    ("guardrails",  "Guardrails",    False),
    ("evals",       "Evals + Obs",   False),
]


def _right_panel(right_col):
    with right_col:
        st.markdown(
            '<div class="rpanel"><div class="rpanel-title">AI Pipeline</div>',
            unsafe_allow_html=True,
        )
        active = st.session_state.get("active_stage", "ingestion")

        for key, label, done in STAGES:
            if done:
                icon  = "✓"
                style = "ok"
            else:
                icon  = "○"
                style = "dim"

            is_sel = active == key
            btn_label = f"{icon}  {label}"
            # Highlight selected with a subtle prefix
            if is_sel:
                btn_label = f"▸  {icon}  {label}"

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
# INGESTION — Overview tab
# ══════════════════════════════════════════════════════════════════════════════

def _ingestion_overview():
    st.markdown("## Ingestion")
    st.markdown("_Turn messy procurement files into structured, retrieval-ready data._")
    st.markdown("")

    # Flow diagram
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

    # Per-step explanation
    steps = [
        (
            "Parsing",
            "app/ingestion.py → parse_with_llamaparse()",
            "LlamaParse converts raw files into Markdown, preserving tables and OCR content from "
            "scanned pages. The output is a list of page-level documents.",
        ),
        (
            "Structure",
            "app/ingestion.py → normalize_llamaparse_output()\napp/models.py → DocumentElement",
            "The Markdown output is split into typed blocks: heading, paragraph, list, table. "
            "Each block becomes a DocumentElement with an element_id, type, order, and page_number.",
        ),
        (
            "Metadata",
            "app/models.py → Document, DocumentMetadata",
            "Every element carries provenance: source_path, parser, page_number, element_id, "
            "ingested_at, page_count. This metadata flows through to every downstream chunk.",
        ),
        (
            "Chunking",
            "app/chunking.py → chunk_document()",
            "Elements are grouped into retrieval-ready Chunks (≤1 200 chars). "
            "Tables are never split mid-row. Headings stay attached to their content. "
            "Page ranges are preserved on every chunk.",
        ),
    ]

    for name, code_ref, desc in steps:
        with st.expander(f"**{name}**"):
            st.markdown(desc)
            st.markdown(
                f'<div class="mono">{code_ref}</div>',
                unsafe_allow_html=True,
            )


# ══════════════════════════════════════════════════════════════════════════════
# INGESTION — Process Document tab
# ══════════════════════════════════════════════════════════════════════════════

def _ingestion_process():
    st.markdown("## Process Document")
    st.markdown("")

    uploaded = st.file_uploader(
        "Drop a procurement file",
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
        ext = Path(uploaded.name).suffix.lower().lstrip(".")
        parseable = {"pdf", "docx", "xlsx"}
        if ext not in parseable:
            st.warning(f"`.{ext}` is not yet supported by the LlamaParse parser. "
                       f"Currently supported: PDF, DOCX, XLSX.")
            return

        # Save to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
            tmp.write(uploaded.getbuffer())
            tmp_path = Path(tmp.name)

        # ── Run pipeline with live status ──────────────────────────────────
        status_slot = st.empty()

        def show_status(lines: list[str]):
            status_slot.markdown(
                '<div class="mono">' + "<br>".join(lines) + "</div>",
                unsafe_allow_html=True,
            )

        show_status([
            "⏳  Ingestion …",
            "⏳  Parsing …",
            "●   Structure",
            "●   Metadata",
            "●   Chunking",
            "●   Embedding",
            "●   Vector index",
        ])

        try:
            from app.ingestion import ingest_and_chunk_document

            t0 = time.time()
            doc, chunks = ingest_and_chunk_document(tmp_path)
            parse_time = round(time.time() - t0, 1)

            show_status([
                '<span class="ok">✓  Ingestion</span>',
                f'<span class="ok">✓  Parsing &nbsp;&nbsp;&nbsp; ({parse_time}s · LlamaParse)</span>',
                f'<span class="ok">✓  Structure &nbsp; ({len(doc.elements)} elements)</span>',
                f'<span class="ok">✓  Metadata &nbsp;&nbsp; (parser · page · element_id · ingested_at)</span>',
                f'<span class="ok">✓  Chunking &nbsp;&nbsp; ({len(chunks)} chunks)</span>',
                "⏳  Embedding …",
                "●   Vector index",
            ])

            from app.vector_store import add_chunks
            t1 = time.time()
            n_indexed = add_chunks(chunks)
            embed_time = round(time.time() - t1, 1)
            _refresh_collection()

            show_status([
                '<span class="ok">✓  Ingestion</span>',
                f'<span class="ok">✓  Parsing &nbsp;&nbsp;&nbsp; ({parse_time}s · LlamaParse)</span>',
                f'<span class="ok">✓  Structure &nbsp; ({len(doc.elements)} elements)</span>',
                '<span class="ok">✓  Metadata &nbsp;&nbsp; (parser · page · element_id · ingested_at)</span>',
                f'<span class="ok">✓  Chunking &nbsp;&nbsp; ({len(chunks)} chunks)</span>',
                f'<span class="ok">✓  Embedding &nbsp; ({embed_time}s · all-MiniLM-L6-v2)</span>',
                f'<span class="ok">✓  Vector index ({n_indexed} vectors · ChromaDB HNSW)</span>',
            ])

            tmp_path.unlink(missing_ok=True)

        except Exception as exc:
            st.error(f"Pipeline error: {exc}")
            tmp_path.unlink(missing_ok=True)
            return

        # ── Transformation summary ─────────────────────────────────────────
        st.markdown("")
        st.markdown("---")
        st.markdown("#### Transformation")

        r1, r2 = st.columns(2)
        with r1:
            st.markdown('<div class="label">Input</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="mono">{uploaded.name}<br>{ext.upper()} · {_human_size(uploaded.size)}</div>',
                unsafe_allow_html=True,
            )
        with r2:
            st.markdown('<div class="label">Output</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="mono">'
                f'pages   : {doc.metadata.data.get("page_count", "—")}<br>'
                f'elements: {len(doc.elements)}<br>'
                f'chunks  : {len(chunks)}<br>'
                f'vectors : {n_indexed}'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown("")
        if st.button("Explore document →", type="secondary"):
            st.session_state["selected_doc"] = doc.document_id
            st.session_state["active_stage"] = "explorer"
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# DOCUMENT EXPLORER
# ══════════════════════════════════════════════════════════════════════════════

def _explorer(doc_id: str):
    st.markdown(f"## `{doc_id}`")

    chunk_ids, chunk_texts, chunk_metas = _doc_chunks(doc_id)
    if not chunk_ids:
        st.warning("No chunks found for this document. Has it been processed?")
        return

    n = len(chunk_ids)
    meta0 = chunk_metas[0] if chunk_metas else {}

    # Derive stats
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

    # ── Overview ───────────────────────────────────────────────────────────
    with tabs[0]:
        st.markdown('<div class="label">Document</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Chunks",  n)
        c2.metric("Pages",   len(all_pages) if all_pages else "—")
        c3.metric("Parser",  meta0.get("parser", "llamaparse"))
        c4.metric("Vectors", n)

        st.markdown("")
        st.markdown('<div class="label">Source</div>', unsafe_allow_html=True)
        src = meta0.get("source_path", "")
        st.markdown(
            f'<div class="mono">path  : {src or "—"}<br>'
            f'parser: {meta0.get("parser", "llamaparse")}<br>'
            f'model : all-MiniLM-L6-v2 · 384-dim · ChromaDB HNSW</div>',
            unsafe_allow_html=True,
        )

        st.markdown("")
        st.markdown('<div class="label">Element types across all chunks</div>', unsafe_allow_html=True)
        import pandas as pd
        if type_counts:
            df = pd.DataFrame(
                [{"type": k, "count": v} for k, v in type_counts.most_common()],
            )
            st.dataframe(df, hide_index=True, use_container_width=False)

    # ── Parsed Content ─────────────────────────────────────────────────────
    with tabs[1]:
        st.markdown('<div class="label">Input → LlamaParse → Markdown</div>', unsafe_allow_html=True)

        # Derive pages from chunks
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
            st.text_area(f"Page {sel_page} content", value=combined[:5000],
                         height=300, disabled=True, label_visibility="visible")

            # Render tables on this page
            table_chunks = [
                (cid, txt) for cid, txt in page_chunks
                if "|" in txt and "\n" in txt
            ]
            if table_chunks:
                st.markdown(f"**{len(table_chunks)} table(s) on page {sel_page}**")
                for cid, txt in table_chunks[:2]:
                    lines = [l for l in txt.strip().split("\n") if l.strip()]
                    if len(lines) >= 3:
                        try:
                            import pandas as pd
                            header = [c.strip() for c in lines[0].split("|") if c.strip()]
                            rows = []
                            for row_line in lines[2:]:
                                row = [c.strip() for c in row_line.split("|") if c.strip()]
                                if row:
                                    rows.append(row)
                            if header and rows:
                                mc = max(len(header), max((len(r) for r in rows), default=0))
                                header = (header + [""] * mc)[:mc]
                                rows   = [(r + [""] * mc)[:mc] for r in rows]
                                st.dataframe(
                                    pd.DataFrame(rows, columns=header),
                                    use_container_width=True,
                                )
                        except Exception:
                            st.code(txt[:600])
        else:
            # Fallback: show first 3 chunks as text
            combined = "\n\n---\n\n".join(chunk_texts[:3])
            st.text_area("Content preview (first 3 chunks)", value=combined[:5000],
                         height=300, disabled=True, label_visibility="visible")

    # ── Structure ──────────────────────────────────────────────────────────
    with tabs[2]:
        st.markdown('<div class="label">Document hierarchy from extracted elements</div>',
                    unsafe_allow_html=True)

        # Reconstruct a simple outline from heading-type chunks
        heading_chunks = [
            (cid, txt, cmeta)
            for cid, txt, cmeta in zip(chunk_ids, chunk_texts, chunk_metas)
            if "heading" in (cmeta.get("element_types") or "")
        ]

        if heading_chunks:
            st.markdown("**Outline** (heading chunks)")
            outline_lines = []
            for _, txt, _ in heading_chunks[:40]:
                first_line = txt.split("\n")[0].strip()
                depth = len(first_line) - len(first_line.lstrip("#"))
                indent = "  " * max(0, depth - 1)
                clean = first_line.lstrip("#").strip()[:90]
                outline_lines.append(f"{indent}{'▸' if depth <= 1 else '·'} {clean}")
            st.markdown("\n".join(outline_lines))
        else:
            st.markdown("No heading elements found in this document's chunks.")

        st.markdown("")
        st.markdown('<div class="label">Element type distribution</div>',
                    unsafe_allow_html=True)
        if type_counts:
            import pandas as pd
            df = pd.DataFrame(
                [{"element_type": k, "count": v, "% of chunks": f"{v/n*100:.0f}%"}
                 for k, v in type_counts.most_common()]
            )
            st.dataframe(df, hide_index=True, use_container_width=False)

        st.markdown(
            '<div class="callout">'
            'Metadata preserves provenance so every retrieved chunk can be traced back '
            'to its exact source: document, page, section, and element order.'
            '</div>',
            unsafe_allow_html=True,
        )

    # ── Chunks ─────────────────────────────────────────────────────────────
    with tabs[3]:
        st.markdown(
            '<div class="callout">'
            'Structure-aware chunking preserves document context — tables stay intact, '
            'headings stay attached to their content — instead of blindly splitting by token count.'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown("")

        chunk_labels = [
            f"#{i:03d}  p.{chunk_metas[i].get('start_page','-')}–"
            f"{chunk_metas[i].get('end_page','-')}  "
            f"{(chunk_metas[i].get('element_types') or '?').split(',')[0]}  "
            f"{chunk_texts[i][:55]}…"
            for i in range(n)
        ]
        sel = st.selectbox("Select chunk", range(n),
                           format_func=lambda i: chunk_labels[i],
                           key="explorer_chunk_sel")

        sel_meta = chunk_metas[sel]
        sel_text = chunk_texts[sel]

        ca, cb = st.columns([1, 2])
        with ca:
            st.markdown(
                f'<div class="mono">'
                f'chunk_id<br>&nbsp;&nbsp;{chunk_ids[sel]}<br><br>'
                f'pages<br>&nbsp;&nbsp;{sel_meta.get("page_numbers", "—")}<br><br>'
                f'types<br>&nbsp;&nbsp;{sel_meta.get("element_types", "—")}<br><br>'
                f'chars<br>&nbsp;&nbsp;{sel_meta.get("char_count", len(sel_text))}<br><br>'
                f'parser<br>&nbsp;&nbsp;{sel_meta.get("parser", "llamaparse")}'
                f'</div>',
                unsafe_allow_html=True,
            )
        with cb:
            st.text_area("Content", value=sel_text, height=240,
                         disabled=True, label_visibility="visible")

    # ── Embeddings ─────────────────────────────────────────────────────────
    with tabs[4]:
        st.markdown("#### Chunk → Embedding → Vector store")
        st.markdown("")

        sel_text_emb = chunk_texts[
            st.session_state.get("explorer_chunk_sel", 0)
        ]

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

        with st.spinner("Computing embedding for selected chunk…"):
            try:
                from app.vector_store import get_embedding_function
                fn  = get_embedding_function()
                vec = fn([sel_text_emb])[0]
                vec_str = (
                    "[" +
                    ", ".join(f"{v:.4f}" for v in vec[:16]) +
                    f", … ({len(vec)} total dims)]"
                )
                st.markdown('<div class="label">Vector preview (first 16 of 384 dims)</div>',
                            unsafe_allow_html=True)
                st.markdown(
                    f'<div class="mono">{vec_str}</div>',
                    unsafe_allow_html=True,
                )
            except Exception as exc:
                st.warning(f"Could not generate embedding: {exc}")

        st.markdown("")
        st.markdown(
            '<div class="callout">'
            'Embeddings convert text into 384-dimensional vectors. '
            'Semantically similar chunks end up close together in vector space, '
            'enabling retrieval by meaning rather than keyword matching.'
            '</div>',
            unsafe_allow_html=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
# EMBEDDINGS stage page
# ══════════════════════════════════════════════════════════════════════════════

def _page_embeddings():
    st.markdown("## Embeddings")
    st.markdown("")

    st.markdown("""
<div class="mono">
RAG-ready chunk
        │
        ▼
  all-MiniLM-L6-v2     ← local · sentence-transformers
        │
        ▼
  384-dim vector
        │
        ▼
  ChromaDB (local)      ← persistent · HNSW index · cosine distance
        │
        ▼
  HNSW index
</div>
""", unsafe_allow_html=True)

    st.markdown("")
    st.markdown("---")

    s = _stats()
    e1, e2, e3 = st.columns(3)
    e1.metric("Model",       "all-MiniLM-L6-v2")
    e2.metric("Dimensions",  384)
    e3.metric("Vectors",     s["vectors"])

    st.markdown("")

    explanations = [
        (
            "Why all-MiniLM-L6-v2?",
            "Fast, compact, and well-suited for semantic similarity in English text. "
            "Runs locally — no API calls. 384 dimensions keeps the index small without "
            "sacrificing retrieval quality at this stage."
        ),
        (
            "Why ChromaDB?",
            "Single local store for both chunk text and vectors, with no external database "
            "required at this stage. Persistent on disk at data/chroma/."
        ),
        (
            "Why HNSW?",
            "Hierarchical Navigable Small World — approximate nearest-neighbour search. "
            "Sub-linear query time as the collection grows. ChromaDB uses it internally "
            "with cosine distance, which suits embedding similarity."
        ),
    ]
    for title, body in explanations:
        with st.expander(f"**{title}**"):
            st.markdown(body)

    # Sample index records
    st.markdown("---")
    st.markdown("#### Sample index records")
    col = _collection()
    if col and col.count() > 0:
        try:
            r = col.get(limit=min(10, col.count()), include=["metadatas"])
            import pandas as pd
            rows = [
                {
                    "chunk_id":    mid,
                    "document_id": m.get("document_id", ""),
                    "pages":       m.get("page_numbers", ""),
                    "types":       (m.get("element_types") or "").split(",")[0],
                    "chars":       m.get("char_count", ""),
                }
                for mid, m in zip(r["ids"], r["metadatas"])
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        except Exception as exc:
            st.warning(f"Could not fetch index sample: {exc}")
    else:
        st.info("No vectors indexed yet. Process a document first.")


# ══════════════════════════════════════════════════════════════════════════════
# FUTURE STAGES
# ══════════════════════════════════════════════════════════════════════════════

FUTURE_DESCRIPTIONS = {
    "retrieval": {
        "title": "Retrieval",
        "flow":  "Query → semantic / lexical search → ranked evidence",
        "body": """
When implemented, this stage will:

- Accept a natural-language procurement query
- Convert it to a vector using the same embedding model
- Run approximate nearest-neighbour search over the HNSW index
- Return the top-k most relevant chunks with distances and provenance

The user will be able to see exactly which chunks were retrieved and why.
""",
        "note": "Depends on: Embeddings (done)",
    },
    "generation": {
        "title": "Generation",
        "flow":  "Evidence → LLM → cited answer",
        "body": """
When implemented, this stage will include an **Ask Documents** interface:

- User enters a procurement question
- Retrieval stage surfaces relevant chunks
- An LLM generates a grounded answer with inline citations
- Every claim is traceable back to a specific chunk, page, and document

No hallucination — the LLM will only use retrieved evidence.
""",
        "note": "Depends on: Retrieval (not yet built)",
    },
    "comparison": {
        "title": "Vendor Comparison",
        "flow":  "Vendor A vs Vendor B → structured attributes + evidence",
        "body": """
When implemented, this stage will:

- Extract structured attributes from each vendor's documents (price, SLA, terms, risk clauses)
- Display a side-by-side comparison table with source evidence
- Surface differences that matter for procurement decisions

Depends on both retrieval and structured extraction over multiple documents.
""",
        "note": "Depends on: Generation (not yet built)",
    },
    "guardrails": {
        "title": "Guardrails",
        "flow":  "Input → validation → output → citation check → response",
        "body": """
When implemented:

- Input validation: detect prompt injection, off-topic queries, adversarial inputs
- Output validation: verify citations exist, block hallucinated answers
- Security controls: PII detection, data-access scoping per document set
- Audit trail: every rejected or modified response is logged

Every generated answer will pass through this layer before being shown.
""",
        "note": "Depends on: Generation (not yet built)",
    },
    "evals": {
        "title": "Evals + Observability",
        "flow":  "Traces · metrics · failures · latency · answer quality",
        "body": """
When implemented:

**Retrieval evals**: precision@k, recall@k, MRR against a labelled procurement test set

**Generation evals**: faithfulness, answer relevance, citation accuracy

**Observability**: per-request latency, token usage, failure rate, retrieval hit/miss traces

This stage makes the system measurable and debuggable — not just functional.
""",
        "note": "Depends on: Generation + Guardrails (not yet built)",
    },
}


def _page_future(key: str):
    info = FUTURE_DESCRIPTIONS.get(key, {})
    title = info.get("title", key.title())
    flow  = info.get("flow", "")
    body  = info.get("body", "")
    note  = info.get("note", "")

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

    if note:
        st.markdown(
            f'<div class="callout">{note}</div>',
            unsafe_allow_html=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def run():
    # Initialise session state
    if "active_stage" not in st.session_state:
        st.session_state["active_stage"] = "ingestion"

    # Left sidebar
    _left_sidebar()

    # Body: main content | right pipeline panel
    main_col, right_col = st.columns([5, 1], gap="medium")

    # Right pipeline panel (renders buttons; may change active_stage)
    _right_panel(right_col)

    # Main content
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

        elif stage in FUTURE_DESCRIPTIONS:
            _page_future(stage)

        else:
            # Fallback
            st.markdown("## Procurement Intelligence")
            st.markdown("Select a stage from the right panel or a document from the sidebar.")
