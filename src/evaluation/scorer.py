"""Multi-metric evaluation scorer.

Supports standard classification metrics (accuracy, f1, precision, recall)
and custom metric functions. Handles abstain labels by filtering them
before evaluation.
"""

import logging
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

logger = logging.getLogger(__name__)

METRIC_REGISTRY: Dict[str, Callable] = {
    "accuracy": accuracy_score,
    "f1": lambda y_true, y_pred: f1_score(y_true, y_pred, average="binary", zero_division=0),
    "f1_micro": lambda y_true, y_pred: f1_score(y_true, y_pred, average="micro", zero_division=0),
    "f1_macro": lambda y_true, y_pred: f1_score(y_true, y_pred, average="macro", zero_division=0),
    "precision": lambda y_true, y_pred: precision_score(y_true, y_pred, average="binary", zero_division=0),
    "recall": lambda y_true, y_pred: recall_score(y_true, y_pred, average="binary", zero_division=0),
}


class Scorer:
    """Multi-metric scorer for classification evaluation.

    Args:
        metrics: List of metric names from METRIC_REGISTRY
            (e.g., ["accuracy", "f1"]).
        custom_metric_funcs: Optional dict mapping metric names to
            callables with signature (golds, preds, probs) -> float.
        abstain_label: Label value to filter out before scoring (-1 by default).
    """

    def __init__(
        self,
        metrics: Optional[List[str]] = None,
        custom_metric_funcs: Optional[Dict[str, Callable[..., float]]] = None,
        abstain_label: int = -1,
    ) -> None:
        self.abstain_label = abstain_label
        self.metric_funcs: Dict[str, Callable] = {}

        if metrics:
            for name in metrics:
                if name not in METRIC_REGISTRY:
                    raise ValueError(
                        f"Unknown metric '{name}'. Available: {list(METRIC_REGISTRY.keys())}"
                    )
                self.metric_funcs[name] = METRIC_REGISTRY[name]

        if custom_metric_funcs:
            self.metric_funcs.update(custom_metric_funcs)

        if not self.metric_funcs:
            self.metric_funcs["accuracy"] = METRIC_REGISTRY["accuracy"]

    def score(
        self,
        golds: np.ndarray,
        preds: Optional[np.ndarray] = None,
        probs: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Compute all configured metrics.

        Args:
            golds: Ground truth labels.
            preds: Predicted labels (optional if probs provided).
            probs: Predicted probabilities (optional).

        Returns:
            Dict mapping metric names to score values.
        """
        if preds is None and probs is not None:
            preds = probs.argmax(axis=1)
        if preds is None:
            raise ValueError("Either preds or probs must be provided")

        # Filter abstain labels
        active = golds != self.abstain_label
        golds = golds[active]
        preds = preds[active]
        if probs is not None:
            probs = probs[active]

        if len(golds) == 0:
            return {name: 0.0 for name in self.metric_funcs}

        results: Dict[str, float] = {}
        for name, func in self.metric_funcs.items():
            try:
                results[name] = float(func(golds, preds))
            except Exception as e:
                logger.warning("Metric '%s' failed: %s", name, e)
                results[name] = 0.0

        return results
