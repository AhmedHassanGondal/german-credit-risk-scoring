# 🏦 German Credit Risk Scoring

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)

A **production-style, cost-sensitive credit-default model** on the UCI *Statlog
German Credit* dataset — the classic benchmark for the kind of scoring problem
German banks, insurers and fintechs (think SCHUFA-style risk assessment) solve
every day.

The point of this project is not just to fit a classifier, but to do the things
that matter in a real credit decisioning system:

- **Optimise for business cost, not accuracy** — the data ships with a cost
  matrix where approving a loan that defaults is **5× more expensive** than
  rejecting a good customer. The decision threshold is tuned to minimise that
  cost.
- **Ship it as a service** — a typed **FastAPI** scoring endpoint and an
  interactive **Streamlit** app, both backed by the same scikit-learn pipeline.
- **Be reproducible and tested** — one command trains the model; `pytest`
  covers data, model, cost metric and API; CI runs on every push; a `Dockerfile`
  builds a ready-to-serve image.
- **Be explainable** — permutation importance and an optional SHAP summary,
  because credit decisions must be auditable.

---

## 📊 Results

Held-out test set (200 applicants), gradient-boosting model, threshold chosen on
out-of-fold training predictions to minimise expected cost:

| Metric | Value |
| ------ | ----- |
| ROC-AUC | **0.79** |
| PR-AUC | **0.63** |
| Cost-optimal threshold | 0.13 |
| **Expected cost** (5×FN + 1×FP) | **107** |
| Cost per applicant | 0.54 |
| Defaults caught (recall on bad credit) | **54 / 60 (90%)** |

> The cost-optimal threshold deliberately accepts more false positives (good
> customers wrongly flagged) in order to catch the expensive defaults: only **6**
> of 60 defaulters slip through. A naïve 0.5 threshold optimises accuracy and
> lets far more costly defaults through.

**Top drivers** (permutation importance, ROC-AUC):

| Rank | Feature | Importance |
| ---- | ------- | ---------- |
| 1 | Checking-account status | 0.100 |
| 2 | Credit amount | 0.070 |
| 3 | Loan duration | 0.055 |
| 4 | Credit history | 0.029 |
| 5 | Purpose | 0.029 |

These line up with domain intuition: liquidity (checking account), exposure
(amount), and tenor (duration) dominate default risk.

---

## 🗂️ Project structure

```
german-credit-risk-scoring/
├── data/
│   ├── german.data            # UCI dataset (committed; openly redistributable)
│   └── README.md              # provenance, schema, license
├── src/credit_risk/
│   ├── config.py              # paths, schema, cost matrix, category labels
│   ├── data.py                # load + decode codes to readable labels
│   ├── features.py            # ColumnTransformer (scale + one-hot)
│   ├── model.py               # pipeline factory (LR / RF / GBM)
│   ├── evaluate.py            # cost-sensitive metric + threshold optimiser
│   ├── train.py               # train, tune threshold, persist artifact
│   ├── explain.py             # permutation importance + optional SHAP
│   └── api.py                 # FastAPI scoring service
├── app/streamlit_app.py       # interactive scoring UI
├── tests/                     # data / model / API tests (pytest)
├── ci.example.yml             # GitHub Actions CI (tests + smoke-train); see below
├── Dockerfile                 # builds a ready-to-serve image
├── pyproject.toml
└── requirements.txt
```

---

## 🚀 Quickstart

```bash
# 1. Install
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

# 2. Train (writes models/credit_risk_model.joblib + metrics.json)
python -m credit_risk.train --model gradient_boosting

# 3. Test
pytest

# 4a. Serve the REST API
uvicorn credit_risk.api:app --reload
#     -> open http://127.0.0.1:8000/docs

# 4b. or launch the Streamlit app
streamlit run app/streamlit_app.py
```

### Score an applicant via the API

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
        "checking_status": "< 0 DM",
        "duration_months": 48,
        "credit_history": "critical / other credits elsewhere",
        "purpose": "business",
        "credit_amount": 9000,
        "savings_status": "< 100 DM",
        "employment_since": "< 1 year",
        "installment_rate": 4,
        "age_years": 24,
        "housing": "for free"
      }'
```

```json
{
  "default_probability": 0.71,
  "decision": "decline",
  "risk_band": "high",
  "threshold": 0.128,
  "model_name": "gradient_boosting"
}
```

### Run with Docker

```bash
docker build -t credit-risk .
docker run -p 8000:8000 credit-risk
# the model is trained at build time, so /predict works immediately
```

---

## 🧠 Design notes

- **Cost-sensitive by construction.** `evaluate.expected_cost` implements the
  dataset's 5:1 cost matrix; `optimal_threshold` scans thresholds to minimise it.
  Linear/tree models also receive `class_weight={good:1, bad:5}`.
- **No leakage.** The decision threshold is selected from *out-of-fold*
  predictions on the training split (`cross_val_predict`), never on the test set.
- **Robust serving.** One-hot encoding uses `handle_unknown="ignore"`, so unseen
  categories at inference time degrade gracefully instead of crashing.
- **Readable everywhere.** Raw `Axy` category codes are decoded once, so EDA,
  SHAP plots and API payloads all use human labels.

---

## 🎯 What this project demonstrates

End-to-end ML engineering: clean package layout, an sklearn `Pipeline`,
**business-cost-aware** modelling and threshold selection, **model serving**
(FastAPI + Streamlit), **explainability**, **tests + CI**, and
**containerisation** — the workflow expected of a data scientist shipping a
model into a regulated, decision-making context.

---

## ⚙️ Enabling CI

A ready-to-use GitHub Actions workflow lives at `ci.example.yml` (runs `pytest`
and a smoke-train on every push/PR). To activate it, move it into place:

```bash
mkdir -p .github/workflows && git mv ci.example.yml .github/workflows/ci.yml
git commit -m "ci: enable GitHub Actions" && git push
```

> It ships outside `.github/workflows/` only because the initial push used a
> token without the `workflow` OAuth scope. Adding the file via the GitHub web
> UI, or after `gh auth refresh -s workflow`, also works.

## 📚 Data & license

Dataset: *Statlog (German Credit Data)*, UCI Machine Learning Repository
(Prof. Hans Hofmann). See [`data/README.md`](data/README.md) for the schema,
category encodings and the cost matrix. Code is released under the MIT License
(see [`LICENSE`](LICENSE)).
