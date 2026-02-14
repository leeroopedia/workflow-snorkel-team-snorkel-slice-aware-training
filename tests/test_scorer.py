"""Tests for the evaluation Scorer."""

import numpy as np

from src.evaluation.scorer import Scorer


def test_scorer_accuracy():
    """Test accuracy scoring."""
    scorer = Scorer(metrics=["accuracy"])
    golds = np.array([0, 0, 1, 1])
    preds = np.array([0, 1, 1, 1])

    results = scorer.score(golds=golds, preds=preds)
    assert "accuracy" in results
    assert results["accuracy"] == 0.75


def test_scorer_abstain_filtering():
    """Test that abstain labels (-1) are filtered out."""
    scorer = Scorer(metrics=["accuracy"])
    golds = np.array([0, -1, 1, 1, -1])
    preds = np.array([0, 0, 1, 1, 0])

    results = scorer.score(golds=golds, preds=preds)
    assert results["accuracy"] == 1.0  # Only non-abstain are 0,1,1 -> 0,1,1


def test_scorer_multiple_metrics():
    """Test scoring with multiple metrics."""
    scorer = Scorer(metrics=["accuracy", "f1", "precision", "recall"])
    golds = np.array([0, 0, 1, 1, 1])
    preds = np.array([0, 1, 1, 0, 1])

    results = scorer.score(golds=golds, preds=preds)
    assert len(results) == 4
    assert all(0.0 <= v <= 1.0 for v in results.values())


if __name__ == "__main__":
    test_scorer_accuracy()
    test_scorer_abstain_filtering()
    test_scorer_multiple_metrics()
    print("All scorer tests passed!")
