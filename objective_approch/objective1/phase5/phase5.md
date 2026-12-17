# Objective 1 (a) · Phase 5 — Separate CE/PE × ITM/ATM/OTM models

> **Objective:** *"To apply deep learning approach using option greeks as input to find approximate time value in the option premium."*

| | |
|---|---|
| **Plan reference** | `plan.md` → Phase 2.7, Option B (six regime models) |
| **Status** | Done (pending Colab retrain to ship the six artifacts) |

## Gap addressed (synopsis §7)

> *"Each model is trained separately on call and put option separately for ITM, OTM and ATM."*

The earlier model trained on **CE only, near-ATM** — just 18% of the real dataset
and not the "separate per type/regime" the synopsis describes.

## What we did

- The real dataset already spans everything: **CE 404,674 / PE 412,993** rows across
  ATM / ITM / OTM.
- Regime rule: `ATM` if `|S − K| ≤ 1% × S`, else `ITM` if intrinsic > 0, else `OTM`
  — then prefixed by option type → `CE_ITM, CE_ATM, CE_OTM, PE_ITM, PE_ATM, PE_OTM`.
- Notebook now trains **six independent CNN-LSTMs**, one per regime, each with its
  **own `StandardScaler`**; sequences built per `(strike, expiry)` inside the regime.
- Per-regime **Linear Regression baseline** + metrics → `test_metrics.json`.
- Artifacts: six `option_model_<regime>.keras`, `scalers.pkl`, `model_meta.json`
  (`regimes` + `models` map + `atm_band`), `test_metrics.json`.
- **Routing** wired through: `src/predictor.py` (`regimes()`, `atm_band()`,
  `predict_premium(features, regime)`), `src/utils.py` (`normalize_input(dict, regime)`)
  and `app.py` (computes regime from type + S/K, picks model + scaler).

## Why separate models (not one unified model)

Deep-ITM time value ≈ ₹0 while ATM time value ≈ ₹370 — very different targets. A
per-regime scaler + model stops the easy regimes from dominating the hard ones, and
it produces the **per-segment CNN-vs-LR(-vs-BS)** comparison objective (d) needs.

## Files / evidence

| Artifact | Location |
|---|---|
| Regime assignment | notebook cell 12 (`ATM_BAND`) |
| Feature/target defs | notebook cell 14 |
| Training loop (6 models) | notebook cells 16, 18 |
| Per-regime comparison | notebook cell 20 |
| Regime routing | `src/predictor.py`, `src/utils.py`, `app.py` |
| Smoke test | [`../tests/test_colab_option_training.py`](../tests/test_colab_option_training.py) |

## Verification

Local harness run with the real parquet: **PASSED** — six models trained, artifacts
emitted, sequence counts `CE_ITM 40,488 · CE_ATM 8,971 · CE_OTM 64,728 ·
PE_ITM 39,972 · PE_ATM 9,354 · PE_OTM 66,220`. Full (200-epoch) run happens on Colab.
