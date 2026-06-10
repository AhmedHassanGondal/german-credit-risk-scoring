"""Train a credit-risk model and persist the artifact + metrics.

Usage
-----
    python -m credit_risk.train --model gradient_boosting

Outputs (written to ``models/``):
    credit_risk_model.joblib   the fitted Pipeline + chosen threshold
    metrics.json               held-out evaluation report
"""

from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from credit_risk import config
from credit_risk.data import load_credit_data
from credit_risk.evaluate import evaluate, optimal_threshold
from credit_risk.model import build_pipeline


def train(model_name: str = "gradient_boosting") -> dict:
    X, y = load_credit_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )

    pipeline = build_pipeline(model_name)

    # Choose the cost-optimal threshold using out-of-fold predictions on the
    # training set, so the threshold is not tuned on the held-out test set.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    oof_proba = cross_val_predict(
        pipeline, X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]
    threshold = optimal_threshold(y_train, oof_proba)

    # Fit on all training data and evaluate on the untouched test set.
    pipeline.fit(X_train, y_train)
    test_proba = pipeline.predict_proba(X_test)[:, 1]
    report = evaluate(y_test, test_proba, threshold=threshold)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": pipeline, "threshold": threshold, "model_name": model_name},
        config.MODEL_PATH,
    )
    metrics = {"model_name": model_name, **report.as_dict()}
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the credit-risk model.")
    parser.add_argument(
        "--model",
        default="gradient_boosting",
        choices=["logistic_regression", "random_forest", "gradient_boosting"],
    )
    args = parser.parse_args()

    metrics = train(args.model)
    print(f"Model:            {metrics['model_name']}")
    print(f"ROC-AUC:          {metrics['roc_auc']:.3f}")
    print(f"PR-AUC:           {metrics['pr_auc']:.3f}")
    print(f"Threshold:        {metrics['threshold']:.3f}")
    print(f"Expected cost:    {metrics['expected_cost']:.0f}")
    print(f"Cost/applicant:   {metrics['cost_per_applicant']:.3f}")
    print(f"Confusion matrix: {np.array(metrics['confusion_matrix']).tolist()}")
    print(f"Saved model ->    {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
