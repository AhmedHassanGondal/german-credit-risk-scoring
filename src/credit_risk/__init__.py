"""German Credit Risk Scoring — a production-style credit default model.

Public API:
    load_credit_data        -> tidy, human-readable DataFrame + target
    build_pipeline          -> sklearn Pipeline (preprocessing + classifier)
    expected_cost           -> cost-sensitive metric using the UCI cost matrix
    optimal_threshold       -> decision threshold that minimises expected cost
"""

from credit_risk.data import load_credit_data
from credit_risk.model import build_pipeline
from credit_risk.evaluate import expected_cost, optimal_threshold

__all__ = [
    "load_credit_data",
    "build_pipeline",
    "expected_cost",
    "optimal_threshold",
]

__version__ = "1.0.0"
