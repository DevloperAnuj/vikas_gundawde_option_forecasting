# Objective 3 (c) · Phase 3 — Inference engine

> **Objective:** *"To apply Convolution Neural Network Long Short-Term Memory (CNN-LSTM) to approximate change in option price."*

| | |
|---|---|
| **Plan reference** | `plan.md` → Phase 4, step 4.2 |
| **Status** | Done |

## What we did

- `src/predictor.py` loads `option_model.keras` lazily and runs single-point
  inference: the 8-feature snapshot is tiled to `SEQ_LEN = 10` time steps.
- Handles both model kinds via `model_target()` — time-value model (current
  objective) and the legacy premium model.
- `app.py` consumes the prediction and reconstructs premium when needed.

## Files / evidence

- `src/predictor.py`, `app.py`

## Verification

Manual inference returns a finite value; the sequence shape `(1, 10, 8)` matches
the training input. `py_compile` passes for all touched modules.
