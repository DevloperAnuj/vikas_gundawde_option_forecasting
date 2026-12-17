# Objective 1 (a) · Phase 2 — Time-value target & retrain

> **Objective:** *"To apply deep learning approach using option greeks as input to find approximate time value in the option premium."*

| | |
|---|---|
| **Plan reference** | `plan.md` → Phase 2 (adapted for objective (a)) |
| **Status** | Done |

## The problem we found

The model was trained on `TARGET_COL = 'premium'` — the **whole premium**, not the
**time value** the objective asks for. Time value was only derived afterwards in
the UI (`premium − intrinsic`), so the deep-learning step was not actually
solving the objective.

## What we did

- Added `intrinsic_value = max(S−K, 0)` for CE / `max(K−S, 0)` for PE.
- Added `time_value = clip(premium − intrinsic_value, 0, ∞)`.
- Set `TARGET_COL = 'time_value'`; renamed the output layer `time_value_out`.
- Emitted `model_meta.json` = `{target, features, seq_len}` alongside the model.
- `src/predictor.py::model_target()` reads the meta file; `app.py` reconstructs
  `premium = time_value + intrinsic` for a time-value model and keeps the legacy
  path for the old artifact (backward compatible).
- Fixed `MAPE` exploding on near-zero time values (deep-ITM options) by masking
  targets `<= ₹1`.

## Files / evidence

| Artifact | Location |
|---|---|
| Target definition | `option_trading_colab_training.ipynb` cells 10, 14 |
| Model target marker | `model/model_meta.json` (written on retrain) |
| Backward-compatible predictor | `src/predictor.py::model_target` |
| Dashboard adaptation | `app.py` (prediction block + time-value panel) |

## Verification

`../tests/test_colab_option_training.py` asserts `TARGET_COL == 'time_value'`, that
`model_meta.json` exists with `target == 'time_value'`, and that metrics are
finite. The Colab T4 run completed; `model/` now holds the retrained artifacts and
`model/model_meta.json` reports `target='time_value'` (verified loadable locally
with Keras 3.15.1 — see `model/README.md`).
