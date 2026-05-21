"""Tests for the concept-alignment metric and the benchmark Jaccard metric."""

import numpy as np
import pytest

from protein_fitness_concepts.benchmark import topk_jaccard
from protein_fitness_concepts.concepts import (
    ConceptAnnotations,
    align_features_to_concepts,
    auroc_vectorised,
    build_synthetic_annotations,
    feature_concept_auroc,
)


def test_auroc_matches_sklearn():
    sklearn = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    scores = rng.standard_normal((200, 3))
    labels = (rng.random(200) < 0.4).astype(float)
    ours = auroc_vectorised(scores, labels)
    for j in range(3):
        ref = sklearn.roc_auc_score(labels, scores[:, j])
        assert ours[j] == pytest.approx(ref, abs=1e-6)


def test_auroc_handles_ties():
    # constant scores => AUROC exactly 0.5 (no discrimination)
    scores = np.ones((50, 1))
    labels = np.array([1, 0] * 25, dtype=float)
    assert auroc_vectorised(scores, labels)[0] == pytest.approx(0.5)


def test_auroc_nan_when_single_class():
    scores = np.random.randn(20, 2)
    labels = np.ones(20)  # no negatives
    out = auroc_vectorised(scores, labels)
    assert np.all(np.isnan(out))


def test_auroc_ignores_nan_labels():
    sklearn = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(1)
    scores = rng.standard_normal((100, 1))
    labels = (rng.random(100) < 0.5).astype(float)
    masked = labels.copy()
    masked[::5] = np.nan  # mark some unknown
    keep = ~np.isnan(masked)
    ref = sklearn.roc_auc_score(labels[keep], scores[keep, 0])
    assert auroc_vectorised(scores, masked)[0] == pytest.approx(ref, abs=1e-6)


def test_perfectly_aligned_feature_scores_near_one():
    # Build a feature whose activation perfectly ranks one concept.
    n = 300
    rng = np.random.default_rng(2)
    concept = (rng.random(n) < 0.3).astype(np.float32)
    # feature activation: high on concept residues, low elsewhere
    feat = concept * (1.0 + rng.random(n)) + (1 - concept) * 0.0
    other = rng.standard_normal(n).clip(min=0)
    acts = np.stack([feat, other], axis=1).astype(np.float32)
    ann = ConceptAnnotations(names=["target", "noise"], matrix=np.stack([concept, (rng.random(n) < 0.3)], axis=1))

    auroc = feature_concept_auroc(acts, ann)
    # feature 0 should align almost perfectly with concept 0
    assert auroc[0, 0] > 0.95
    report = align_features_to_concepts(auroc, ann.names, activations=acts)
    assert 0.0 <= report["mean_max_auroc"] <= 1.0
    assert report["per_feature"][0]["best_concept"] == "target"
    assert report["per_concept_best_feature"]["target"]["auroc"] > 0.95


def test_folding_rewards_anticorrelated_features():
    # A feature that fires on the *complement* of a concept still aligns (low AUROC
    # -> folded to high).
    n = 200
    rng = np.random.default_rng(3)
    concept = (rng.random(n) < 0.4).astype(np.float32)
    anti = (1 - concept) * (1.0 + rng.random(n))
    acts = anti[:, None].astype(np.float32)
    ann = ConceptAnnotations(names=["c"], matrix=concept[:, None])
    auroc = feature_concept_auroc(acts, ann)
    assert auroc[0, 0] < 0.2  # strongly anti-correlated
    report = align_features_to_concepts(auroc, ann.names, fold=True)
    assert report["mean_max_auroc"] > 0.8  # folded back up


def test_metric_runs_on_synthetic_annotations():
    rng = np.random.default_rng(4)
    acts = rng.random((400, 50)).astype(np.float32)
    ann = build_synthetic_annotations(400, seed=4)
    auroc = feature_concept_auroc(acts, ann)
    report = align_features_to_concepts(auroc, ann.names, activations=acts, min_active_fraction=1e-3)
    assert report["n_scored_features"] > 0
    assert 0.0 <= report["mean_max_auroc"] <= 1.0


def test_topk_jaccard_metric():
    # saliency that ranks exactly the functional residues at the top => Jaccard 1
    sal = np.zeros(20)
    functional = {3, 7, 11, 15}
    for p in functional:
        sal[p] = 10.0
    assert topk_jaccard(sal, functional, k=4) == pytest.approx(1.0)
    # disjoint top-k => Jaccard 0
    sal2 = np.zeros(20)
    sal2[[0, 1, 2, 4]] = 5.0
    assert topk_jaccard(sal2, functional, k=4) == pytest.approx(0.0)
    # no functional residues => nan
    assert np.isnan(topk_jaccard(sal, set()))
