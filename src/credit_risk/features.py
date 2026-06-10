"""Feature preprocessing: a single, reusable ColumnTransformer.

Numeric features are standardised; categorical features are one-hot encoded
with ``handle_unknown="ignore"`` so that unseen categories at inference time do
not crash the pipeline.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from credit_risk import config


def build_preprocessor() -> ColumnTransformer:
    """Return the preprocessing ColumnTransformer for the credit features."""
    numeric = Pipeline(steps=[("scaler", StandardScaler())])
    categorical = Pipeline(
        steps=[
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            )
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric, config.NUMERIC_FEATURES),
            ("cat", categorical, config.CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
