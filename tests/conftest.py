"""Shared pytest fixtures."""

import sys
from pathlib import Path

import pytest

# Make the src/ layout importable without installation.
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(scope="session")
def credit_data():
    from credit_risk.data import load_credit_data

    return load_credit_data()
