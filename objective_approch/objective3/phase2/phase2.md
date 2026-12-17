# Objective 3 (c) · Phase 2 — CNN-LSTM architecture, training & export

> **Objective:** *"To apply Convolution Neural Network Long Short-Term Memory (CNN-LSTM) to approximate change in option price."*

| | |
|---|---|
| **Plan reference** | `plan.md` → Phase 2 |
| **Status** | Done |

## Architecture

```
Input (batch, 10, 8)
  Conv1D(64, k=3, causal, ReLU)
  Conv1D(32, k=3, causal, ReLU)
  MaxPooling1D(2) -> Dropout(0.2)
  LSTM(64, return_sequences=True)
  LSTM(32) -> Dropout(0.2)
  Dense(32, ReLU) -> Dense(16, ReLU) -> Dense(1)   # time_value_out
```

- Compiled with Adam (lr=1e-3), `loss='mse'`, `metrics=['mae']`.
- Callbacks: `EarlyStopping(patience=15)`, `ReduceLROnPlateau`, `ModelCheckpoint`.
- Trains up to 200 epochs, batch size 32.

## What we did

- Implemented/verified the architecture and training loop.
- Renamed the output to `time_value_out` (objective 1 alignment).
- Added masked MAPE (near-zero time values no longer blow up the metric).
- Export: six per-regime `option_model_<REGIME>.keras` (`CE`/`PE` × `ITM`/`ATM`/`OTM`),
  `scalers.pkl`, `feature_columns.pkl`, `model_meta.json`, `training_history.png`.

## Files / evidence

- `option_trading_colab_training.ipynb` cells 20, 22, 24, 26, 30, 32, 34.

## Verification

Local end-to-end smoke run `../../objective1/tests/test_colab_option_training.py` → `PASSED`
(CNN-LSTM beat the linear baseline by ~45% MSE after only 2 epochs).
Full run happens on the Colab T4 GPU.
