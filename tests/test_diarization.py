"""
tests/test_diarization.py — tests for the diarization clustering logic that
don't require downloading pyannote's gated pretrained models.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diarization.pipeline import DiarizationConfig, SpeakerDiarizationPipeline


def test_clustering_separates_distinct_speakers():
    """
    Two well-separated embedding clusters should be split into 2 speakers.
    Note: embeddings are constructed as unit-norm base vectors + small noise,
    not raw Gaussian offsets -- cosine distance measures angle, not magnitude,
    so two Gaussian blobs centered far apart in Euclidean space don't
    necessarily separate cleanly under cosine distance in high dimensions.
    Real speaker embeddings (x-vectors, d-vectors) behave like the former.
    """
    cfg = DiarizationConfig(clustering_threshold=0.5, min_speakers=1, max_speakers=10)
    pipeline = SpeakerDiarizationPipeline(cfg)

    rng = np.random.RandomState(42)
    base_a = rng.normal(size=16)
    base_a /= np.linalg.norm(base_a)
    base_b = rng.normal(size=16)
    base_b /= np.linalg.norm(base_b)

    speaker_a = base_a[None, :] + rng.normal(scale=0.02, size=(5, 16))
    speaker_b = base_b[None, :] + rng.normal(scale=0.02, size=(5, 16))
    embeddings = np.concatenate([speaker_a, speaker_b], axis=0)

    labels = pipeline._cluster(embeddings)
    n_clusters = len(set(labels))
    assert n_clusters == 2
    # All of speaker_a's points should share a label, distinct from speaker_b's
    assert len(set(labels[:5])) == 1
    assert len(set(labels[5:])) == 1
    assert labels[0] != labels[5]


def test_clustering_single_embedding_returns_one_cluster():
    cfg = DiarizationConfig()
    pipeline = SpeakerDiarizationPipeline(cfg)
    embeddings = np.random.RandomState(0).normal(size=(1, 16))
    labels = pipeline._cluster(embeddings)
    assert len(labels) == 1
    assert labels[0] == 0


def test_clustering_respects_max_speakers():
    cfg = DiarizationConfig(clustering_threshold=0.01, max_speakers=3)  # tiny threshold -> would over-split
    pipeline = SpeakerDiarizationPipeline(cfg)

    rng = np.random.RandomState(1)
    embeddings = rng.normal(size=(10, 16)) * 10  # spread out, would form many clusters at threshold 0.01

    labels = pipeline._cluster(embeddings)
    assert len(set(labels)) <= cfg.max_speakers


def test_clustering_respects_min_speakers():
    cfg = DiarizationConfig(clustering_threshold=100.0, min_speakers=2)  # huge threshold -> would collapse to 1
    pipeline = SpeakerDiarizationPipeline(cfg)

    rng = np.random.RandomState(2)
    embeddings = rng.normal(size=(6, 16))

    labels = pipeline._cluster(embeddings)
    assert len(set(labels)) >= cfg.min_speakers
