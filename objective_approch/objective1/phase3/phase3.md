# Objective 1 (a) · Phase 3 — Local inference engine

> **Objective:** *"To apply deep learning approach using option greeks as input to find approximate time value in the option premium."*

| | |
|---|---|
| **Plan reference** | `plan.md` → Phase 4 |
| **Status** | Done |

## What we did

- `src/utils.py` — `black_scholes_greeks()`, `normalize_input()` (ordered columns
  → `StandardScaler.transform`).
- `src/predictor.py` — lazy model singleton, `SEQ_LEN = 10`, single-snapshot
  inference (the 8-feature vector is tiled across 10 time steps).
- Greeks flow straight from the dashboard inputs into the model, matching the
  training features exactly.

## Files / evidence

- `src/utils.py`, `src/predictor.py`
- `model/option_model_<REGIME>.keras` (six regimes), `model/scalers.pkl`, `model/feature_columns.pkl`, `model/model_meta.json`

## Verification

Manual run: `black_scholes_greeks()` → `normalize_input()` → `predict_premium()`
returns a finite value; the feature order matches `feature_columns.pkl`.
