# Objective 3 (c) · Phase 3 — Inference engine

> **Objective:** *"To apply Convolution Neural Network Long Short-Term Memory (CNN-LSTM) to approximate change in option price."*

| | |
|---|---|
| **Plan reference** | `plan.md` → Phase 4, step 4.2 |
| **Status** | Done |

## What we did

- `src/predictor.py` lazily loads the regime model selected from `model_meta.json`
  (`option_model_<REGIME>.keras`) and runs single-point inference: the 8-feature
  snapshot is tiled to `SEQ_LEN = 10` time steps.
- `model_target()` reports the target kind — the shipped models predict
  `time_value`; premium is reconstructed as `max(time_value, 0) + intrinsic`.
- `app.py` consumes the prediction and reconstructs premium when needed.

## Files / evidence

- `src/predictor.py`, `app.py`

## Verification

Manual inference returns a finite value; the sequence shape `(1, 10, 8)` matches
the training input. `py_compile` passes for all touched modules.
