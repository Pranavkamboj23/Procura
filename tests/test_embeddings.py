
"""Tests for PROCURA embedding generation."""

import numpy as np
import pytest

from app.retrieval import embeddings as embeddings_module
from app.retrieval.embeddings import EmbeddingError, EmbeddingGenerator


class FakeEmbeddingModel:
    """Simulate the Sentence Transformers model."""

    def __init__(self, model_name, device=None):
        self.model_name = model_name
        self.device = device
        self.last_input = None
        self.last_options = None

    def get_sentence_embedding_dimension(self):
        return 384

    def encode(self, sentences, **kwargs):
        self.last_input = sentences
        self.last_options = kwargs

        if isinstance(sentences, str):
            return np.ones(384, dtype=np.float32)

        return np.ones((len(sentences), 384), dtype=np.float32)


def test_embedding_generator_initializes_model(monkeypatch):
    """The generator should load the configured model."""

    monkeypatch.setattr(
        embeddings_module,
        "SentenceTransformer",
        FakeEmbeddingModel,
    )

    generator = EmbeddingGenerator()

    assert generator.dimension == 384
    assert generator._model.model_name == "BAAI/bge-small-en-v1.5"


def test_embed_documents_returns_correct_dimensions(monkeypatch):
    """Document embeddings should contain 384 values."""

    monkeypatch.setattr(
        embeddings_module,
        "SentenceTransformer",
        FakeEmbeddingModel,
    )

    generator = EmbeddingGenerator()

    vectors = generator.embed_documents(
        ["Tender eligibility requirements.", "Financial turnover criteria."]
    )

    assert len(vectors) == 2
    assert all(len(vector) == 384 for vector in vectors)


def test_embed_query_uses_query_instruction(monkeypatch):
    """Search queries should receive the BGE query instruction."""

    monkeypatch.setattr(
        embeddings_module,
        "SentenceTransformer",
        FakeEmbeddingModel,
    )

    generator = EmbeddingGenerator()
    vector = generator.embed_query("What is the minimum turnover?")

    assert len(vector) == 384
    assert generator._model.last_input == (
        generator.QUERY_INSTRUCTION + "What is the minimum turnover?"
    )


def test_embedding_vectors_are_normalized(monkeypatch):
    """Embedding generation should request normalized vectors."""

    monkeypatch.setattr(
        embeddings_module,
        "SentenceTransformer",
        FakeEmbeddingModel,
    )

    generator = EmbeddingGenerator()
    generator.embed_documents(["Tender requirements"])

    assert generator._model.last_options["normalize_embeddings"] is True


def test_empty_document_list_returns_empty_result(monkeypatch):
    """An empty document list should not invoke model encoding."""

    monkeypatch.setattr(
        embeddings_module,
        "SentenceTransformer",
        FakeEmbeddingModel,
    )

    generator = EmbeddingGenerator()

    assert generator.embed_documents([]) == []


def test_embed_documents_rejects_empty_text(monkeypatch):
    """Empty document passages should be rejected."""

    monkeypatch.setattr(
        embeddings_module,
        "SentenceTransformer",
        FakeEmbeddingModel,
    )

    generator = EmbeddingGenerator()

    with pytest.raises(ValueError):
        generator.embed_documents(["Valid text", "   "])


def test_embed_query_rejects_empty_query(monkeypatch):
    """Empty queries should be rejected."""

    monkeypatch.setattr(
        embeddings_module,
        "SentenceTransformer",
        FakeEmbeddingModel,
    )

    generator = EmbeddingGenerator()

    with pytest.raises(ValueError):
        generator.embed_query("   ")


def test_embedding_generator_rejects_wrong_dimension(monkeypatch):
    """Models with incompatible dimensions should be rejected."""

    class WrongDimensionModel(FakeEmbeddingModel):
        def get_sentence_embedding_dimension(self):
            return 768

    monkeypatch.setattr(
        embeddings_module,
        "SentenceTransformer",
        WrongDimensionModel,
    )

    with pytest.raises(EmbeddingError, match="Expected 384 dimensions"):
        EmbeddingGenerator()
