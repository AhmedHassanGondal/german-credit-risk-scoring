"""Data-contract tests."""

from credit_risk import config


def test_shape_and_columns(credit_data):
    X, y = credit_data
    assert len(X) == 1000
    assert list(X.columns) == config.FEATURE_COLUMNS
    assert X.shape[1] == 20


def test_target_is_binary_with_expected_rate(credit_data):
    _, y = credit_data
    assert set(y.unique()) <= {0, 1}
    # The dataset is a documented 70/30 good/bad split.
    assert abs(y.mean() - 0.30) < 0.01


def test_no_missing_values(credit_data):
    X, y = credit_data
    assert not X.isna().any().any()
    assert not y.isna().any()


def test_categoricals_are_decoded(credit_data):
    X, _ = credit_data
    # Decoded labels should not look like raw "Axy" codes.
    assert "no checking account" in set(X["checking_status"].unique())
    assert not X["checking_status"].astype(str).str.fullmatch(r"A\d+").any()
