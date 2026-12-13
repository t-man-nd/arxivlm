"""SourceAdapter runtime-checkable protocol for official scholarly API adapters."""

from __future__ import annotations

from datetime import date
from typing import Protocol, runtime_checkable

from arxivlm.core.schemas import Page, PaperIn, QueryPlan, RawPaper


@runtime_checkable
class SourceAdapter(Protocol):
    """Protocol implemented by arXiv, OpenAlex, Crossref, Semantic Scholar, and PubMed adapters."""

    name: str

    async def search(
        self,
        plan: QueryPlan,
        cursor: str | None = None,
        limit: int = 100,
        since_date: date | None = None,
    ) -> Page[RawPaper]:
        """Fetch one page of raw paper records matching the query plan."""
        ...

    def to_paper(self, raw: RawPaper) -> PaperIn:
        """Convert an adapter-specific raw payload into a normalized PaperIn."""
        ...
