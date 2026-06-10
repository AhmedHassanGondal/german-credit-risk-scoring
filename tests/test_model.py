"""Model + evaluation tests."""

import numpy as np
import pytest

from credit_risk.evaluate import evaluate, expected_cost, optimal_threshold
from credit_risk.model import build_pipeline


@pytest.mark.parametrize(
    "name", ["logistic_regression", "random_forest", "gradient_boosting"]
)
def test_pipeline_fits_and_predicts_proba(name, credit_data):
    X, y = credit_data
    pipeline = build_pipeline(name)
    pipeline.fit(X, y)
    proba = pipeline.predict_proba(X)[:, 1]
    assert proba.shape == (len(X),)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_expected_cost_weights_false_negatives_more():
    y_true = np.array([1, 0])
    one_fn = expected_cost(y_true, np.array([0, 0]))  # miss the default
    one_fp = expected_cost(y_true, np.array([1, 1]))  # reject a good customer
    assert one_fn == 5.0
    assert one_fp == 1.0
    assert one_fn > one_fp


def test_optimal_threshold_in_range_and_reduces_cost(credit_data):
    X, y = credit_data
    pipeline = build_pipeline("logistic_regression").fit(X, y)
    proba = pipeline.predict_proba(X)[:, 1]
    threshold = optimal_threshold(y, proba)
    assert 0.0 <= threshold <= 1.0
    cost_optimal = expected_cost(y, (proba >= threshold).astype(int))
    cost_default = expected_cost(y, (proba >= 0.5).astype(int))
    assert cost_optimal <= cost_default


def test_evaluation_report_fields(credit_data):
    X, y = credit_data
    pipeline = build_pipeline("gradient_boosting").fit(X, y)
    proba = pipeline.predict_proba(X)[:, 1]
    report = evaluate(y, proba).as_dict()
    for key in ("roc_auc", "pr_auc", "f1", "threshold", "expected_cost"):
        assert key in report
    assert 0.0 <= report["roc_auc"] <= 1.0
