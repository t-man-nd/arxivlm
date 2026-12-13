"""Unit spec tests for T-004: pipeline/embed.py and search/rerank.py (no network, no ONNX downloads)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any
from uuid import uuid4

import numpy as np
import pytest

from arxivlm.core.config import Settings
from arxivlm.pipeline.embed import (
    DeterministicHashEmbedder,
    Embedder,
    FastEmbedder,
    format_paper_text,
)
from arxivlm.search.rerank import (
    FastEmbedReranker,
    PassthroughReranker,
    Reranker,
    build_reranker,
)


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _l2_norm(vec: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in vec))


def test_format_paper_text_combines_title_and_abstract() -> None:
    assert (
        format_paper_text("Attention Is All You Need", "We propose a new simple network architecture.")
        == "Attention Is All You Need. We propose a new simple network architecture."
    )
    assert format_paper_text("Attention Is All You Need", None) == "Attention Is All You Need"
    assert format_paper_text("  Attention Is All You Need  ", "   ") == "Attention Is All You Need"


def test_embedder_protocol_runtime_checkable() -> None:
    hash_embedder = DeterministicHashEmbedder(dim=384)
    assert isinstance(hash_embedder, Embedder)
    assert hash_embedder.dim == 384

    class CustomFakeEmbedder:
        dim: int = 384

        def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
            return [[0.0] * self.dim for _ in texts]

        def embed_query(self, text: str) -> list[float]:
            return [0.0] * self.dim

    assert isinstance(CustomFakeEmbedder(), Embedder)
    assert not isinstance(object(), Embedder)


def test_deterministic_hash_embedder_normalization_and_similarity() -> None:
    embedder = DeterministicHashEmbedder(dim=384)
    assert embedder.embed_texts([]) == []

    text_a = "Transformer self-attention neural machine translation benchmark"
    text_b = "Neural machine translation with transformer self-attention layers"
    text_unrelated = "Coral reef calcification oceanography marine carbonate chemistry"

    vecs = embedder.embed_texts([text_a, text_b, text_unrelated])
    assert len(vecs) == 3
    for vec in vecs:
        assert len(vec) == 384
        assert all(isinstance(v, float) for v in vec)
        assert math.isclose(_l2_norm(vec), 1.0, rel_tol=1e-5, abs_tol=1e-5)

    # Deterministic across repeated calls and embed_query matches embed_texts
    q_vec = embedder.embed_query(text_a)
    assert len(q_vec) == 384
    assert all(math.isclose(x, y, rel_tol=1e-7, abs_tol=1e-7) for x, y in zip(q_vec, vecs[0], strict=True))

    sim_related = _cosine_similarity(vecs[0], vecs[1])
    sim_unrelated = _cosine_similarity(vecs[0], vecs[2])
    assert sim_related > 0.5
    assert sim_unrelated < 0.3
    assert sim_related > sim_unrelated


def test_fast_embedder_lazy_loads_and_l2_normalizes(monkeypatch: pytest.MonkeyPatch) -> None:
    init_calls: list[dict[str, Any]] = []
    embed_calls: list[tuple[list[str], int | None]] = []

    class FakeTextEmbedding:
        def __init__(self, model_name: str, **kwargs: Any) -> None:
            init_calls.append({"model_name": model_name, **kwargs})

        def embed(
            self,
            documents: str | Iterable[str],
            batch_size: int = 256,
            **_: Any,
        ) -> Iterable[np.ndarray]:
            docs = [documents] if isinstance(documents, str) else list(documents)
            embed_calls.append((docs, batch_size))
            for idx, _ in enumerate(docs):
                raw = np.zeros(384, dtype=np.float32)
                raw[0] = 3.0 + idx
                raw[1] = 4.0
                yield raw

    monkeypatch.setattr("fastembed.TextEmbedding", FakeTextEmbedding)

    embedder = FastEmbedder(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        batch_size=64,
    )
    assert isinstance(embedder, Embedder)
    assert embedder.dim == 384
    # Must lazy-load: no ONNX initialization on __init__ or empty input
    assert init_calls == []
    assert embedder.embed_texts([]) == []
    assert init_calls == []

    vecs = embedder.embed_texts(["Paper one. Abstract one.", "Paper two. Abstract two."])
    assert len(init_calls) == 1
    assert init_calls[0]["model_name"] == "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    assert len(vecs) == 2
    assert len(vecs[0]) == 384
    assert math.isclose(vecs[0][0], 0.6, rel_tol=1e-5)
    assert math.isclose(vecs[0][1], 0.8, rel_tol=1e-5)
    assert math.isclose(_l2_norm(vecs[0]), 1.0, rel_tol=1e-5)
    assert math.isclose(_l2_norm(vecs[1]), 1.0, rel_tol=1e-5)

    q_vec = embedder.embed_query("multilingual retrieval")
    # Model instance is reused across calls
    assert len(init_calls) == 1
    assert len(q_vec) == 384
    assert math.isclose(_l2_norm(q_vec), 1.0, rel_tol=1e-5)


def test_passthrough_reranker_no_onnx_load(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbid_cross_encoder(*_: Any, **__: Any) -> None:
        raise AssertionError("PassthroughReranker must never load TextCrossEncoder")

    monkeypatch.setattr("fastembed.rerank.cross_encoder.TextCrossEncoder", _forbid_cross_encoder)

    reranker = PassthroughReranker()
    assert isinstance(reranker, Reranker)
    assert reranker.rerank("graph transformers", [], top_n=200) == {}

    id_1, id_2, id_3 = uuid4(), uuid4(), uuid4()
    items = [
        (id_1, "First ranked paper"),
        (id_2, "Second ranked paper"),
        (id_3, "Third ranked paper"),
    ]
    scores = reranker.rerank("graph transformers", items, top_n=2)
    assert isinstance(scores, dict)
    if scores:
        assert list(scores.keys()) == [id_1, id_2]
        assert scores[id_1] >= scores[id_2]


def test_fastembed_reranker_lazy_loads_and_caps_top_n(monkeypatch: pytest.MonkeyPatch) -> None:
    init_calls: list[str] = []
    rerank_calls: list[tuple[str, list[str]]] = []

    class FakeTextCrossEncoder:
        def __init__(self, model_name: str, **_: Any) -> None:
            init_calls.append(model_name)

        def rerank(self, query: str, documents: Iterable[str], **_: Any) -> Iterable[float]:
            docs = list(documents)
            rerank_calls.append((query, docs))
            # Score documents inversely to input order so we can verify exact mapping
            return [float(idx + 1) * 0.25 for idx in range(len(docs))]

    monkeypatch.setattr("fastembed.rerank.cross_encoder.TextCrossEncoder", FakeTextCrossEncoder)

    reranker = FastEmbedReranker(model_name="jinaai/jina-reranker-v2-base-multilingual")
    assert isinstance(reranker, Reranker)
    assert init_calls == []
    assert reranker.rerank("query", [], top_n=200) == {}
    assert init_calls == []

    items = [(uuid4(), f"Document number {i}") for i in range(5)]
    scores = reranker.rerank("neural retrieval", items, top_n=3)

    assert init_calls == ["jinaai/jina-reranker-v2-base-multilingual"]
    assert len(rerank_calls) == 1
    assert rerank_calls[0][0] == "neural retrieval"
    assert len(rerank_calls[0][1]) == 3
    assert set(scores.keys()) == {items[0][0], items[1][0], items[2][0]}
    assert math.isclose(scores[items[0][0]], 0.25, rel_tol=1e-6)
    assert math.isclose(scores[items[1][0]], 0.50, rel_tol=1e-6)
    assert math.isclose(scores[items[2][0]], 0.75, rel_tol=1e-6)


def test_format_paper_text_punctuation_truncation_and_unicode() -> None:
    assert format_paper_text("What Is Attention?", "Self-attention mechanism.") == (
        "What Is Attention? Self-attention mechanism."
    )
    assert format_paper_text(" Eureka! ", "Discovery.") == "Eureka! Discovery."
    assert format_paper_text("Title", "1234567890abcdef", max_chars=10) == "Title. 1234567890"
    vn_text = format_paper_text(
        "Mô hình ngôn ngữ lớn tiếng Việt",
        "Nghiên cứu truy xuất thông tin khoa học đa ngôn ngữ.",
    )
    assert vn_text == "Mô hình ngôn ngữ lớn tiếng Việt. Nghiên cứu truy xuất thông tin khoa học đa ngôn ngữ."


def test_deterministic_hash_embedder_edge_inputs_and_invalid_dim() -> None:
    with pytest.raises(ValueError, match="positive"):
        DeterministicHashEmbedder(dim=0)
    with pytest.raises(ValueError, match="positive"):
        DeterministicHashEmbedder(dim=-8)

    embedder = DeterministicHashEmbedder(dim=384)
    edge_inputs = [
        "",
        "   ??? !!! ...   ",
        "a in the of to",
        "Mô hình ngôn ngữ lớn cho bài toán truy xuất văn bản khoa học tiếng Việt",
    ]
    vecs = embedder.embed_texts(edge_inputs)
    assert len(vecs) == len(edge_inputs)
    for vec in vecs:
        assert len(vec) == 384
        assert math.isclose(_l2_norm(vec), 1.0, rel_tol=1e-5, abs_tol=1e-5)


def test_fast_embedder_dim_mismatch_and_zero_vector(monkeypatch: pytest.MonkeyPatch) -> None:
    class BadDimTextEmbedding:
        def __init__(self, model_name: str, **_: Any) -> None:
            self.model_name = model_name

        def embed(self, documents: Iterable[str], **_: Any) -> Iterable[np.ndarray]:
            for _ in documents:
                yield np.ones(128, dtype=np.float32)

    monkeypatch.setattr("fastembed.TextEmbedding", BadDimTextEmbedding)
    bad_embedder = FastEmbedder(dim=384)
    with pytest.raises(ValueError, match="Expected embedding dim 384"):
        bad_embedder.embed_texts(["test document"])

    class ZeroVecTextEmbedding:
        def __init__(self, model_name: str, **_: Any) -> None:
            self.model_name = model_name

        def embed(self, documents: Iterable[str], **_: Any) -> Iterable[np.ndarray]:
            for _ in documents:
                yield np.zeros(384, dtype=np.float32)

    monkeypatch.setattr("fastembed.TextEmbedding", ZeroVecTextEmbedding)
    zero_embedder = FastEmbedder(dim=384)
    zero_vecs = zero_embedder.embed_texts(["zero vec doc"])
    assert len(zero_vecs) == 1
    assert len(zero_vecs[0]) == 384
    assert all(v == 0.0 for v in zero_vecs[0])


def test_build_reranker_and_non_positive_top_n(monkeypatch: pytest.MonkeyPatch) -> None:
    init_calls: list[str] = []

    class FakeTextCrossEncoder:
        def __init__(self, model_name: str, **_: Any) -> None:
            init_calls.append(model_name)

    monkeypatch.setattr("fastembed.rerank.cross_encoder.TextCrossEncoder", FakeTextCrossEncoder)

    disabled_reranker = build_reranker(Settings(reranker_enabled=False))
    assert isinstance(disabled_reranker, PassthroughReranker)

    enabled_reranker = build_reranker(Settings(reranker_enabled=True))
    assert isinstance(enabled_reranker, FastEmbedReranker)
    # Still lazy: not loaded until non-empty rerank with top_n > 0
    assert init_calls == []
    assert enabled_reranker.rerank("query", [(uuid4(), "doc")], top_n=0) == {}
    assert enabled_reranker.rerank("query", [(uuid4(), "doc")], top_n=-5) == {}
    assert init_calls == []
