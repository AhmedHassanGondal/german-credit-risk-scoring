"""Model factory: preprocessing + classifier as one sklearn Pipeline."""

from __future__ import annotations

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from credit_risk import config
from credit_risk.features import build_preprocessor

# Class weights help the model pay attention to the costly minority (defaults).
_CLASS_WEIGHT = {0: 1.0, 1: config.COST_FALSE_NEGATIVE}


def _make_classifier(name: str):
    if name == "logistic_regression":
        return LogisticRegression(
            max_iter=1000,
            class_weight=_CLASS_WEIGHT,
            random_state=config.RANDOM_STATE,
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=3,
            class_weight=_CLASS_WEIGHT,
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        )
    if name == "gradient_boosting":
        # GradientBoosting has no class_weight; the cost is handled via the
        # decision threshold chosen in evaluate.optimal_threshold instead.
        return GradientBoostingClassifier(random_state=config.RANDOM_STATE)
    raise ValueError(
        f"Unknown model '{name}'. Choose from: "
        "logistic_regression, random_forest, gradient_boosting"
    )


def build_pipeline(model_name: str = "gradient_boosting") -> Pipeline:
    """Return an end-to-end Pipeline(preprocessor -> classifier)."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", _make_classifier(model_name)),
        ]
    )
