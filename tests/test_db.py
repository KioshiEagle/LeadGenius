"""Tests du cache sémantique (ChromaDB et embeddings simulés)."""
import hashlib
from unittest.mock import MagicMock, patch

import pytest

from db import VectorRequestCache


@pytest.fixture
def mock_collection():
    with patch("db.chromadb.PersistentClient") as mock_client, patch(
        "db.embedding_functions.SentenceTransformerEmbeddingFunction"
    ):
        collection = MagicMock()
        mock_client.return_value.get_or_create_collection.return_value = collection
        yield collection


def test_add_interaction(mock_collection):
    mock_collection.get.return_value = {"ids": []}
    cache = VectorRequestCache(collection_name="test_cache")

    cache.add_interaction("Quel est votre offre cloud ?", "réponse")

    mock_collection.add.assert_called_once_with(
        documents=["Quel est votre offre cloud ?"],
        metadatas=[{"response": "réponse"}],
        ids=[hashlib.md5("Quel est votre offre cloud ?".encode()).hexdigest()],
    )


def test_add_interaction_skips_duplicates(mock_collection):
    mock_collection.get.return_value = {"ids": ["déjà là"]}
    cache = VectorRequestCache(collection_name="test_cache")

    cache.add_interaction("question", "réponse")

    mock_collection.add.assert_not_called()


def test_get_cached_response_hit(mock_collection):
    mock_collection.count.return_value = 1
    mock_collection.query.return_value = {
        "distances": [[0.1]],
        "metadatas": [[{"response": "réponse en cache"}]],
    }
    cache = VectorRequestCache(collection_name="test_cache")

    response, similarity = cache.get_cached_response("question", similarity_threshold=0.8)

    assert response == "réponse en cache"
    assert similarity == pytest.approx(0.9)


def test_get_cached_response_miss(mock_collection):
    mock_collection.count.return_value = 1
    mock_collection.query.return_value = {
        "distances": [[0.5]],
        "metadatas": [[{"response": "autre"}]],
    }
    cache = VectorRequestCache(collection_name="test_cache")

    response, _ = cache.get_cached_response("question", similarity_threshold=0.8)

    assert response is None


def test_get_cached_response_empty_collection(mock_collection):
    mock_collection.count.return_value = 0
    cache = VectorRequestCache(collection_name="test_cache")

    assert cache.get_cached_response("question") == (None, 0.0)
    mock_collection.query.assert_not_called()
