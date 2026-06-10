"""Load and tidy the German Credit dataset.

The raw file ships categorical attributes as opaque codes (``A11``, ``A34`` ...).
We decode them to readable labels so that exploratory analysis, SHAP plots and
the API payloads are all human-friendly.
"""

from __future__ import annotations

import urllib.request

import pandas as pd

from credit_risk import config


def _ensure_raw_file() -> None:
    """Download the dataset to ``config.RAW_DATA_PATH`` if it is missing."""
    if config.RAW_DATA_PATH.exists():
        return
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(config.DATA_URL, config.RAW_DATA_PATH)


def load_credit_data(decode: bool = True) -> tuple[pd.DataFrame, pd.Series]:
    """Return ``(X, y)`` ready for modelling.

    Parameters
    ----------
    decode:
        If True, replace the ``Axy`` category codes with readable labels.

    Returns
    -------
    X : DataFrame of the 20 feature columns.
    y : Series, 1 = bad credit (default / positive class), 0 = good credit.
    """
    _ensure_raw_file()

    df = pd.read_csv(
        config.RAW_DATA_PATH,
        sep=r"\s+",
        header=None,
        names=config.RAW_COLUMNS,
    )

    if decode:
        for column, mapping in config.CATEGORY_LABELS.items():
            df[column] = df[column].map(mapping).astype("object")

    # Raw target: 1 = good, 2 = bad. Map to {good: 0, bad: 1} so the positive
    # class is a default, which is what the cost matrix penalises.
    y = (df[config.TARGET_COLUMN] == 2).astype(int)
    X = df[config.FEATURE_COLUMNS].copy()
    return X, y


if __name__ == "__main__":  # pragma: no cover - convenience entry point
    X, y = load_credit_data()
    print(f"Loaded {len(X)} rows, {X.shape[1]} features.")
    print(f"Default rate: {y.mean():.1%}")
    print(X.head())
