"""Multilingual 384-d text embeddings via fastembed ONNX and deterministic unit-test hashing."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np

from arxivlm.core.config import get_settings
from arxivlm.core.logging import get_logger

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "with",
    }
)


def format_paper_text(title: str, abstract: str | None = None, max_chars: int = 4000) -> str:
    """Format a paper's title and abstract into a single string suitable for embedding or reranking."""
    clean_title = title.strip()
    clean_abstract = abstract.strip() if abstract is not None else ""
    if not clean_abstract:
        return clean_title
    if max_chars > 0:
        clean_abstract = clean_abstract[:max_chars].rstrip()
    sep = " " if clean_title.endswith((".", "!", "?")) else ". "
    return f"{clean_title}{sep}{clean_abstract}"


def _l2_normalize(vec: np.ndarray[Any, np.dtype[np.floating[Any]]]) -> list[float]:
    arr = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return [float(x) for x in arr.tolist()]


@runtime_checkable
class Embedder(Protocol):
    """Protocol for dense vector embedders producing L2-normalized vectors."""

    dim: int

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of document texts into L2-normalized vectors."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query into an L2-normalized vector."""
        ...


class DeterministicHashEmbedder:
    """Fast deterministic signed feature-hashing embedder for offline unit and integration tests."""

    def __init__(self, dim: int = 384) -> None:
        if dim <= 0:
            raise ValueError("Embedding dimension must be positive")
        self.dim: int = dim

    def _embed_single(self, text: str) -> list[float]:
        normalized = unicodedata.normalize("NFKC", text).lower()
        raw_tokens = _TOKEN_RE.findall(normalized)
        filtered = [tok for tok in raw_tokens if len(tok) > 1 and tok not in _STOPWORDS]
        tokens = filtered or raw_tokens or ["__empty__"]

        features: dict[str, float] = {}
        for tok, count in Counter(tokens).items():
            weight = 1.0 + math.log(count)
            features[tok] = features.get(tok, 0.0) + weight
            if len(tok) >= 5 and tok.endswith("s"):
                stem = tok[:-1]
                features[stem] = features.get(stem, 0.0) + 0.5 * weight

        acc = np.zeros(self.dim, dtype=np.float64)
        for feat, weight in features.items():
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            for proj in range(4):
                slot = int.from_bytes(digest[proj * 4 : (proj + 1) * 4], "little") % self.dim
                sign = 1.0 if (digest[16 + proj] & 1) == 0 else -1.0
                acc[slot] += sign * weight

        if float(np.linalg.norm(acc)) == 0.0:
            fallback = hashlib.sha256(normalized.encode("utf-8")).digest()
            acc[fallback[0] % self.dim] = 1.0

        return _l2_normalize(acc)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Deterministically project each input text onto the unit hypersphere."""
        if not texts:
            return []
        return [self._embed_single(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """Deterministically embed a single query text."""
        return self._embed_single(text)


class FastEmbedder:
    """Lazy-loading ONNX multilingual text embedder backed by ``fastembed.TextEmbedding``."""

    def __init__(
        self,
        model_name: str | None = None,
        batch_size: int | None = None,
        cache_dir: str | None = None,
        dim: int | None = None,
    ) -> None:
        cfg = get_settings()
        self.model_name: str = model_name or cfg.embedding_model
        self.batch_size: int = batch_size if batch_size is not None else cfg.embedding_batch_size
        self.cache_dir: str = cache_dir if cache_dir is not None else cfg.model_cache_dir
        self.dim: int = dim if dim is not None else cfg.embedding_dim
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            import fastembed

            logger.info("fastembed_loading_model", model_name=self.model_name, cache_dir=self.cache_dir)
            self._model = fastembed.TextEmbedding(
                model_name=self.model_name,
                cache_dir=self.cache_dir,
            )
        return self._model

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of texts via ONNX and L2-normalize every output vector."""
        if not texts:
            return []
        model = self._get_model()
        raw_vectors = model.embed(list(texts), batch_size=self.batch_size)
        results: list[list[float]] = []
        for raw_vec in raw_vectors:
            normed = _l2_normalize(np.asarray(raw_vec, dtype=np.float64))
            if len(normed) != self.dim:
                raise ValueError(f"Expected embedding dim {self.dim}, got {len(normed)}")
            results.append(normed)
        return results

    def embed_query(self, text: str) -> list[float]:
        """Embed and L2-normalize a single query string."""
        return self.embed_texts([text])[0]
