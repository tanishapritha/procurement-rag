"""Access control and retrieval boundary abstraction."""

from typing import Any
from pydantic import BaseModel, Field

from app.config import get_logger

logger = get_logger(__name__)


class AccessScope(BaseModel):
    """Explicit access control boundary defining the caller's authorized scope."""

    tenant_id: str | None = None
    document_ids: list[str] | None = None
    vendor_ids: list[str] | None = None
    allowed_scopes: list[str] = Field(default_factory=lambda: ["public", "internal"])

    def is_unrestricted(self) -> bool:
        """Check if scope has no restrictions applied."""
        return (
            self.tenant_id is None
            and self.document_ids is None
            and self.vendor_ids is None
        )


def is_chunk_in_scope(chunk_meta: dict[str, Any], scope: AccessScope | None) -> bool:
    """Evaluate whether a candidate chunk metadata record satisfies the requested AccessScope."""
    if scope is None or scope.is_unrestricted():
        return True

    doc_id = chunk_meta.get("document_id") or chunk_meta.get("document")
    vendor = chunk_meta.get("vendor")
    tenant = chunk_meta.get("tenant_id")
    chunk_scope = chunk_meta.get("access_scope", "internal")

    # 1. Tenant boundary
    if scope.tenant_id and tenant and tenant != scope.tenant_id:
        return False

    # 2. Document IDs boundary
    if scope.document_ids is not None:
        if not doc_id or doc_id not in scope.document_ids:
            return False

    # 3. Vendor IDs boundary
    if scope.vendor_ids is not None:
        if not vendor or vendor.lower() not in [v.lower() for v in scope.vendor_ids]:
            return False

    # 4. Scope level
    if chunk_scope and chunk_scope not in scope.allowed_scopes:
        return False

    return True


def apply_access_scope_to_filter(
    scope: AccessScope | None,
    filter_obj: Any | None = None,
) -> Any:
    """Merge AccessScope constraints into a RetrievalFilter to enforce filtering at the retrieval engine level."""
    from app.retrieval import RetrievalFilter

    base_filter = filter_obj or RetrievalFilter()

    if scope is None or scope.is_unrestricted():
        return base_filter

    # If filter already has a document_id but it's not in allowed document_ids, scope takes precedence
    merged_doc_id = base_filter.document_id
    if scope.document_ids:
        if merged_doc_id and merged_doc_id not in scope.document_ids:
            # Caller requested a document outside their scope -> filter matches nothing
            merged_doc_id = "__DENIED_OUT_OF_SCOPE__"
        elif not merged_doc_id and len(scope.document_ids) == 1:
            merged_doc_id = scope.document_ids[0]

    merged_vendor = base_filter.vendor
    if scope.vendor_ids:
        if merged_vendor and merged_vendor not in scope.vendor_ids:
            merged_vendor = "__DENIED_OUT_OF_SCOPE__"
        elif not merged_vendor and len(scope.vendor_ids) == 1:
            merged_vendor = scope.vendor_ids[0]

    return RetrievalFilter(
        vendor=merged_vendor,
        document_id=merged_doc_id,
        document_type=base_filter.document_type,
        section=base_filter.section,
        min_score=base_filter.min_score,
    )
