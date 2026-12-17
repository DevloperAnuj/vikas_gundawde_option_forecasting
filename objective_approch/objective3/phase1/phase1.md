# Objective 3 (c) · Phase 1 — Sequence dataset

> **Objective:** *"To apply Convolution Neural Network Long Short-Term Memory (CNN-LSTM) to approximate change in option price."*

| | |
|---|---|
| **Plan reference** | `plan.md` → Phase 1, step 1.11 |
| **Status** | Done |

## What we did

- Built sliding-window sequences of length `SEQ_LEN = 10` per `(strike, expiry)`
  group so the CNN-LSTM sees a genuine time series.
- **Fixed a real bug:** synthetic expiries used to roll forward every day, giving
  each `(strike, expiry)` group a single row → sequences silently fell back to a
  meaningless global window. Now generated on **fixed weekly Thursday expiries**.
- The live NSE snapshot (one day only) is no longer allowed to replace the
  training series — it is kept for validation instead.
- Split 70 / 15 / 15 train / validation / test, with NaN assertions.

## Files / evidence

- `option_trading_colab_training.ipynb` cell 6 (data), cells 16, 18 (sequences/split).

## Verification

`../../objective1/tests/test_colab_option_training.py` asserts per-group sequences were built
(`all_X` non-empty) and `X_seq.shape[1] == SEQ_LEN`.
