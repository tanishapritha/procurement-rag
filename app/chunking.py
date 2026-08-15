"""Structure-aware chunking for procurement documents."""

from app.models import Chunk, Document, DocumentElement, ElementType

# Default character boundaries for retrieval-ready chunks
MAX_CHUNK_CHARS: int = 1200
MIN_CHUNK_CHARS: int = 150


def _build_chunk(
    elements: list[DocumentElement],
    document_id: str,
    chunk_index: int,
    source_path_str: str,
    parser_name: str,
    override_content: str | None = None,
) -> Chunk:
    """Helper function to construct a Chunk from a list of DocumentElements."""
    content = override_content if override_content is not None else "\n\n".join(e.content.strip() for e in elements)
    element_ids = [e.element_id for e in elements]
    element_types = [e.element_type for e in elements]

    pages = sorted(list({e.page_number for e in elements if e.page_number is not None}))
    start_page = pages[0] if pages else None
    end_page = pages[-1] if pages else None

    chunk_id = f"{document_id}-chunk-{chunk_index:04d}"

    metadata = {
        "source_path": source_path_str,
        "parser": parser_name,
        "element_count": str(len(elements)),
        "primary_element_type": element_types[0] if element_types else "unknown",
    }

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
        metadata=metadata,
    )


def _split_large_text(text: str, max_chars: int) -> list[str]:
    """Split very large text content into sub-chunks without cutting words/lines."""
    lines = text.split("\n")
    sub_chunks: list[str] = []
    current_lines: list[str] = []
    current_length = 0

    for line in lines:
        line_len = len(line) + 1
        if current_length + line_len > max_chars and current_lines:
            sub_chunks.append("\n".join(current_lines))
            current_lines = [line]
            current_length = line_len
        else:
            current_lines.append(line)
            current_length += line_len

    if current_lines:
        sub_chunks.append("\n".join(current_lines))

    return sub_chunks


def chunk_document(
    doc: Document,
    max_chunk_chars: int = MAX_CHUNK_CHARS,
    min_chunk_chars: int = MIN_CHUNK_CHARS,
) -> list[Chunk]:
    """Convert a canonical Document into structure-aware retrieval-ready Chunks."""
    valid_elements = [e for e in doc.elements if e.content and e.content.strip()]
    if not valid_elements:
        return []

    chunks: list[Chunk] = []
    chunk_index = 0
    current_elements: list[DocumentElement] = []
    current_len = 0

    source_path_str = str(doc.source_path)
    parser_name = doc.metadata.data.get("parser", "llamaparse")

    def flush_current():
        nonlocal chunk_index, current_elements, current_len
        if current_elements:
            chunks.append(
                _build_chunk(
                    elements=current_elements,
                    document_id=doc.document_id,
                    chunk_index=chunk_index,
                    source_path_str=source_path_str,
                    parser_name=parser_name,
                )
            )
            chunk_index += 1
            current_elements = []
            current_len = 0

    for elem in valid_elements:
        elem_content = elem.content.strip()
        elem_len = len(elem_content)

        # 1. Handle Table Elements (Preserve table rows together)
        if elem.element_type == ElementType.TABLE:
            flush_current()
            if elem_len <= max_chunk_chars:
                chunks.append(
                    _build_chunk(
                        elements=[elem],
                        document_id=doc.document_id,
                        chunk_index=chunk_index,
                        source_path_str=source_path_str,
                        parser_name=parser_name,
                    )
                )
                chunk_index += 1
            else:
                # Table exceeds max length; split by table rows
                table_parts = _split_large_text(elem_content, max_chunk_chars)
                for part in table_parts:
                    chunks.append(
                        _build_chunk(
                            elements=[elem],
                            document_id=doc.document_id,
                            chunk_index=chunk_index,
                            source_path_str=source_path_str,
                            parser_name=parser_name,
                            override_content=part,
                        )
                    )
                    chunk_index += 1
            continue

        # 2. Handle Heading Elements
        if elem.element_type == ElementType.HEADING:
            # If we already accumulated sufficient content, flush so heading starts a new chunk
            if current_len >= min_chunk_chars:
                flush_current()
            current_elements.append(elem)
            current_len += elem_len + 2
            continue

        # 3. Handle Single Very Large Paragraph / List Elements
        if elem_len > max_chunk_chars:
            flush_current()
            text_parts = _split_large_text(elem_content, max_chunk_chars)
            for part in text_parts:
                chunks.append(
                    _build_chunk(
                        elements=[elem],
                        document_id=doc.document_id,
                        chunk_index=chunk_index,
                        source_path_str=source_path_str,
                        parser_name=parser_name,
                        override_content=part,
                    )
                )
                chunk_index += 1
            continue

        # 4. Standard Accumulation for Paragraphs and Lists
        if current_len + elem_len + 2 > max_chunk_chars and current_elements:
            flush_current()

        current_elements.append(elem)
        current_len += elem_len + 2

    # Flush remaining elements
    flush_current()

    return chunks
