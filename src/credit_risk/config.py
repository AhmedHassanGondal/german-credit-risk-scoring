"""Central configuration: paths, dataset schema, and the cost matrix.

Keeping the schema in one place means the data loader, the model, the API and
the tests all agree on column names and types.
"""

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "german.data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODEL_PATH = MODELS_DIR / "credit_risk_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

# Source of the dataset if it is not already present locally.
DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "statlog/german/german.data"
)

RANDOM_STATE = 42

# --------------------------------------------------------------------------- #
# Column schema (UCI "Statlog German Credit Data", german.data layout)
# --------------------------------------------------------------------------- #
# 20 attributes + 1 target, whitespace separated. The categorical attributes
# are coded as Axy; we decode them to readable labels in data.py.
RAW_COLUMNS = [
    "checking_status",        # A11..A14   (categorical)
    "duration_months",        # numeric
    "credit_history",         # A30..A34
    "purpose",                # A40..A410
    "credit_amount",          # numeric
    "savings_status",         # A61..A65
    "employment_since",       # A71..A75
    "installment_rate",       # numeric (% of disposable income)
    "personal_status_sex",    # A91..A95
    "other_debtors",          # A101..A103
    "residence_since",        # numeric
    "property_type",          # A121..A124
    "age_years",              # numeric
    "other_installment_plans",# A141..A143
    "housing",                # A151..A153
    "existing_credits",       # numeric
    "job",                    # A171..A174
    "liable_people",          # numeric
    "telephone",              # A191..A192
    "foreign_worker",         # A201..A202
    "target",                 # 1 = good, 2 = bad
]

NUMERIC_FEATURES = [
    "duration_months",
    "credit_amount",
    "installment_rate",
    "residence_since",
    "age_years",
    "existing_credits",
    "liable_people",
]

CATEGORICAL_FEATURES = [
    "checking_status",
    "credit_history",
    "purpose",
    "savings_status",
    "employment_since",
    "personal_status_sex",
    "other_debtors",
    "property_type",
    "other_installment_plans",
    "housing",
    "job",
    "telephone",
    "foreign_worker",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "target"

# Positive class = "bad credit" (a default). We model the probability of default.
# In the raw file: 1 = good, 2 = bad. We map to {good: 0, bad: 1}.
POSITIVE_LABEL = 1  # bad / default

# --------------------------------------------------------------------------- #
# Cost matrix (from the dataset documentation)
# --------------------------------------------------------------------------- #
# It is far worse to grant a loan to a customer who defaults (predict good when
# the truth is bad) than to refuse a good customer. The dataset documents:
#   cost(predict good | actual bad) = 5
#   cost(predict bad  | actual good) = 1
# With our convention (1 = bad = positive), a False Negative is the expensive
# error and a False Positive is the cheap one.
COST_FALSE_NEGATIVE = 5.0  # predicted good (0) but actually bad (1)
COST_FALSE_POSITIVE = 1.0  # predicted bad (1) but actually good (0)

# Decoding maps: raw code -> human-readable label.
CATEGORY_LABELS = {
    "checking_status": {
        "A11": "< 0 DM",
        "A12": "0 <= ... < 200 DM",
        "A13": ">= 200 DM / salary assigned",
        "A14": "no checking account",
    },
    "credit_history": {
        "A30": "no credits / all paid",
        "A31": "all paid at this bank",
        "A32": "existing paid back duly",
        "A33": "past delays in paying",
        "A34": "critical / other credits elsewhere",
    },
    "purpose": {
        "A40": "car (new)",
        "A41": "car (used)",
        "A42": "furniture/equipment",
        "A43": "radio/television",
        "A44": "domestic appliances",
        "A45": "repairs",
        "A46": "education",
        "A47": "vacation",
        "A48": "retraining",
        "A49": "business",
        "A410": "others",
    },
    "savings_status": {
        "A61": "< 100 DM",
        "A62": "100 <= ... < 500 DM",
        "A63": "500 <= ... < 1000 DM",
        "A64": ">= 1000 DM",
        "A65": "unknown / no savings account",
    },
    "employment_since": {
        "A71": "unemployed",
        "A72": "< 1 year",
        "A73": "1 <= ... < 4 years",
        "A74": "4 <= ... < 7 years",
        "A75": ">= 7 years",
    },
    "personal_status_sex": {
        "A91": "male: divorced/separated",
        "A92": "female: divorced/separated/married",
        "A93": "male: single",
        "A94": "male: married/widowed",
        "A95": "female: single",
    },
    "other_debtors": {
        "A101": "none",
        "A102": "co-applicant",
        "A103": "guarantor",
    },
    "property_type": {
        "A121": "real estate",
        "A122": "savings agreement / life insurance",
        "A123": "car or other",
        "A124": "unknown / no property",
    },
    "other_installment_plans": {
        "A141": "bank",
        "A142": "stores",
        "A143": "none",
    },
    "housing": {
        "A151": "rent",
        "A152": "own",
        "A153": "for free",
    },
    "job": {
        "A171": "unemployed / unskilled non-resident",
        "A172": "unskilled resident",
        "A173": "skilled employee / official",
        "A174": "management / self-employed / highly qualified",
    },
    "telephone": {
        "A191": "none",
        "A192": "yes, registered",
    },
    "foreign_worker": {
        "A201": "yes",
        "A202": "no",
    },
}
