"""Optional cross-encoder reranking for top-k RAG candidates via fastembed ONNX."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable
from uuid import UUID

from arxivlm.core.config import Settings, get_settings
from arxivlm.core.logging import get_logger

logger = get_logger(__name__)


@runtime_checkable
class Reranker(Protocol):
    """Protocol for scoring up to ``top_n`` candidate (paper_id, text) pairs against a query."""

    def rerank(
        self,
        query: str,
        items: Sequence[tuple[UUID, str]],
        top_n: int = 200,
    ) -> dict[UUID, float]:
        """Return a mapping of ``paper_id -> rerank_score`` for at most ``top_n`` items."""
        ...


class PassthroughReranker:
    """Default zero-cost reranker that performs no ONNX model loading."""

    def rerank(
        self,
        query: str,
        items: Sequence[tuple[UUID, str]],
        top_n: int = 200,
    ) -> dict[UUID, float]:
        """Return an empty score mapping so RRF ranking stands without cross-encoder overhead."""
        _ = (query, items, top_n)
        return {}


class FastEmbedReranker:
    """Lazy-loading ONNX cross-encoder reranker backed by ``TextCrossEncoder``."""

    def __init__(
        self,
        model_name: str | None = None,
        cache_dir: str | None = None,
        batch_size: int = 64,
    ) -> None:
        cfg = get_settings()
        self.model_name: str = model_name or cfg.reranker_model
        self.cache_dir: str = cache_dir if cache_dir is not None else cfg.model_cache_dir
        self.batch_size: int = batch_size
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            import fastembed.rerank.cross_encoder as cross_encoder

            logger.info("fastembed_loading_reranker", model_name=self.model_name, cache_dir=self.cache_dir)
            self._model = cross_encoder.TextCrossEncoder(
                self.model_name,
                cache_dir=self.cache_dir,
            )
        return self._model

    def rerank(
        self,
        query: str,
        items: Sequence[tuple[UUID, str]],
        top_n: int = 200,
    ) -> dict[UUID, float]:
        """Score at most the first ``top_n`` candidate documents using the cross-encoder."""
        if not items or top_n <= 0:
            return {}
        selected = list(items[:top_n])
        documents = [doc_text for _, doc_text in selected]
        model = self._get_model()
        raw_scores = list(model.rerank(query, documents, batch_size=self.batch_size))
        return {paper_id: float(score) for (paper_id, _), score in zip(selected, raw_scores, strict=True)}


def build_reranker(settings: Settings | None = None) -> Reranker:
    """Construct the configured reranker (FastEmbedReranker if enabled, else PassthroughReranker)."""
    cfg = settings or get_settings()
    if cfg.reranker_enabled:
        return FastEmbedReranker(model_name=cfg.reranker_model, cache_dir=cfg.model_cache_dir)
    return PassthroughReranker()
