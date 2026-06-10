# Dataset — Statlog (German Credit Data)

- **Source:** UCI Machine Learning Repository — *Statlog (German Credit Data)*,
  donated by Prof. Hans Hofmann (University of Hamburg).
- **URL:** https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data
- **File:** `german.data` — 1000 rows, whitespace-separated, 20 attributes + 1
  target. Committed here because it is small (~80 KB) and openly redistributable,
  which keeps the project runnable offline. `credit_risk.data` will re-download
  it automatically if the file is missing.

## Target

The last column: `1 = good credit`, `2 = bad credit`. In code we map it to
`{good: 0, bad: 1}` so the **positive class is a default**.

## Cost matrix (from the dataset documentation)

|                | predicted good | predicted bad |
| -------------- | -------------- | ------------- |
| **actual good** | 0 | 1 |
| **actual bad**  | **5** | 0 |

Approving a loan to a customer who defaults (actual bad → predicted good) is
**5× more costly** than rejecting a good customer. This is why the model is
evaluated and thresholded on **expected cost** rather than accuracy.

## Attributes

20 features: a mix of numeric (duration, credit amount, installment rate,
residence years, age, existing credits, liable people) and categorical
attributes coded as `Axy`. The full code→label mapping lives in
`src/credit_risk/config.py` (`CATEGORY_LABELS`) and is applied at load time, so
all downstream code sees human-readable values such as `"no checking account"`
or `"critical / other credits elsewhere"`.
