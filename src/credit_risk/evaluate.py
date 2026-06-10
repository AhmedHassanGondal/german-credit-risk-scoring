"""Cost-sensitive evaluation.

The headline metric for this dataset is not accuracy but **expected cost**: the
business loses ~5x more on an approved loan that defaults than on a good
customer it turns away. We therefore choose the decision threshold that
minimises total cost, and report cost alongside the usual ranking metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from credit_risk import config


def expected_cost(y_true, y_pred) -> float:
    """Total business cost of a set of hard predictions.

    Uses the dataset cost matrix: a missed default (False Negative) costs
    ``COST_FALSE_NEGATIVE``; a rejected good customer (False Positive) costs
    ``COST_FALSE_POSITIVE``.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    false_negatives = int(np.sum((y_true == 1) & (y_pred == 0)))
    false_positives = int(np.sum((y_true == 0) & (y_pred == 1)))
    return (
        false_negatives * config.COST_FALSE_NEGATIVE
        + false_positives * config.COST_FALSE_POSITIVE
    )


def optimal_threshold(y_true, y_proba) -> float:
    """Return the probability threshold that minimises expected cost."""
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    candidates = np.unique(np.concatenate([[0.0, 1.0], y_proba]))
    best_threshold, best_cost = 0.5, np.inf
    for threshold in candidates:
        cost = expected_cost(y_true, (y_proba >= threshold).astype(int))
        if cost < best_cost:
            best_cost, best_threshold = cost, float(threshold)
    return best_threshold


@dataclass
class EvaluationReport:
    roc_auc: float
    pr_auc: float
    f1: float
    threshold: float
    expected_cost: float
    cost_per_applicant: float
    confusion_matrix: list  # [[TN, FP], [FN, TP]]
    n_samples: int

    def as_dict(self) -> dict:
        return asdict(self)


def evaluate(y_true, y_proba, threshold: float | None = None) -> EvaluationReport:
    """Compute ranking + cost metrics for predicted probabilities."""
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    if threshold is None:
        threshold = optimal_threshold(y_true, y_proba)

    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cost = expected_cost(y_true, y_pred)

    return EvaluationReport(
        roc_auc=float(roc_auc_score(y_true, y_proba)),
        pr_auc=float(average_precision_score(y_true, y_proba)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        threshold=float(threshold),
        expected_cost=float(cost),
        cost_per_applicant=float(cost / len(y_true)),
        confusion_matrix=cm.tolist(),
        n_samples=int(len(y_true)),
    )
