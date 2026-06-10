"""Model explainability.

Provides global feature importance via permutation importance (always
available) and an optional SHAP summary plot (if ``shap`` is installed).
Explainability matters for credit decisions, which are regulated and must be
auditable.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from credit_risk import config
from credit_risk.data import load_credit_data


def _load_artifact():
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No model at {config.MODEL_PATH}. Run `python -m credit_risk.train` first."
        )
    return joblib.load(config.MODEL_PATH)


def permutation_feature_importance(n_repeats: int = 10) -> pd.DataFrame:
    """Return a DataFrame of features ranked by permutation importance."""
    artifact = _load_artifact()
    pipeline = artifact["pipeline"]
    X, y = load_credit_data()

    result = permutation_importance(
        pipeline,
        X,
        y,
        n_repeats=n_repeats,
        random_state=config.RANDOM_STATE,
        scoring="roc_auc",
        n_jobs=-1,
    )
    return (
        pd.DataFrame(
            {
                "feature": X.columns,
                "importance_mean": result.importances_mean,
                "importance_std": result.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )


def shap_summary(output_path: Path | None = None) -> Path | None:
    """Save a SHAP summary plot if ``shap`` is available; otherwise return None."""
    try:
        import shap  # noqa: F401
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    artifact = _load_artifact()
    pipeline = artifact["pipeline"]
    X, _ = load_credit_data()

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    X_transformed = preprocessor.transform(X)
    feature_names = preprocessor.get_feature_names_out()

    explainer = shap.Explainer(classifier, X_transformed, feature_names=feature_names)
    shap_values = explainer(X_transformed[:200])

    output_path = output_path or (config.REPORTS_DIR / "shap_summary.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shap.summary_plot(shap_values, show=False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close()
    return output_path


if __name__ == "__main__":  # pragma: no cover
    print(permutation_feature_importance().head(10).to_string(index=False))
    path = shap_summary()
    print(f"SHAP summary: {path}" if path else "shap not installed; skipped SHAP plot.")
