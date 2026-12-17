"""
Integration tests that download and run real models.

Deselected by default (see ``addopts`` in pyproject.toml); run with::

    pytest -m integration
"""

import numpy as np
import pytest

from implicit_word_network import (
    ContextualEdgeClusterer,
    GazetteerEntityExtractor,
    GLiNEREntityExtractor,
    ImplicitNetworkPipeline,
    SentenceTransformerEmbedder,
    load_example_corpus,
)

pytestmark = pytest.mark.integration


def test_gliner_v25_small_end_to_end():
    pytest.importorskip("gliner")
    extractor = GLiNEREntityExtractor(
        "gliner-community/gliner_small-v2.5",
        labels=["person", "organization", "award", "location"],
        threshold=0.4,
    )
    corpus = load_example_corpus()
    network = ImplicitNetworkPipeline(extractor, window=2).run(corpus.head(2))
    assert network.n_entities > 0 and network.n_edges > 0
    persons = [e for e in network.entities(label="person")]
    assert any("feynman" in e.norm for e in persons)
    assert all(0.4 <= m.score <= 1.0 for m in network.mentions_of(persons[0]))


def test_sentence_transformer_default_model():
    pytest.importorskip("sentence_transformers")
    embedder = SentenceTransformerEmbedder(device="cpu")
    vectors = embedder.encode(
        [
            "Feynman received the Nobel Prize in Physics.",
            "Feynman was awarded the Nobel Prize for physics.",
            "Tomonaga worked in Tokyo.",
        ]
    )
    assert vectors.shape == (3, 768)
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    similarity = vectors @ vectors.T
    assert similarity[0, 1] > similarity[0, 2]


def test_contextual_edges_with_sentence_transformer():
    pytest.importorskip("sentence_transformers")
    texts = [
        "Feynman received the Nobel Prize in Physics. Schwinger shared it with Feynman.",
        "Feynman and Schwinger both worked on quantum electrodynamics.",
        "Feynman played the bongo drums. Schwinger preferred the piano.",
    ]
    extractor = GazetteerEntityExtractor({"PERSON": ["Feynman", "Schwinger"]})
    network = ImplicitNetworkPipeline(extractor, window=1).run(texts)
    clusterer = ContextualEdgeClusterer(SentenceTransformerEmbedder(device="cpu"), eps=0.25)
    clusters = clusterer.cluster_edge(network, ("Feynman", "PERSON"), ("Schwinger", "PERSON"))
    assert sum(c.size for c in clusters) == network.count(
        ("Feynman", "PERSON"), ("Schwinger", "PERSON")
    )
    assert sum(c.weight for c in clusters) == pytest.approx(
        network.weight(("Feynman", "PERSON"), ("Schwinger", "PERSON"))
    )
