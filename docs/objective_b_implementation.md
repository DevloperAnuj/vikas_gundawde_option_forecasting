# Objective (b) Implementation Guide

## Calculate Change in Implied Volatility

**Synopsis wording:** *"To apply deep learning approach to calculate change in implied volatility in the premium values of the strike price."*

---

## 1. Understanding the Problem

### Current State (What We Have)

```
User Inputs IV (e.g., 15%) ──→ CNN-LSTM ──→ Predicted Premium
                                  ▲
                                  │
                          IV is just another input feature
```

### Target State (What We Need)

```
Historical Market Data ──→ LSTM Volatility Model ──→ Predicted IV Change (+2.3%)
                                                           │
                                                           ▼
Current IV (15%) + 2.3% = 17.3% ──→ CNN-LSTM ──→ Predicted Premium
```

**Key difference:** IV is now PREDICTED, not provided by the user. The system learns *how IV evolves* from historical patterns.

---

## 2. Data Requirements

### What data do we need?

| Data | Source | Why |
|------|--------|-----|
| **Nifty50 daily closing prices** (3+ years) | `yfinance "^NSEI"` | To compute daily log returns and realized volatility |
| **Nifty50 options chain** (3+ years) | NSE API / yfinance | To get historical IV values for each strike/expiry |
| **Open Interest** per strike | Options chain | OI changes lead IV changes |
| **Put-Call Ratio** | Derived from chain | Market sentiment indicator |

### Target Variable

We are predicting the **CHANGE** in IV, not the absolute IV:

```
IV_change = IV(t+1) - IV(t)
```

This is better than predicting absolute IV because:
- IV is non-stationary (trends over time)
- Change is stationary (mean-reverting around zero)
- Easier for neural networks to learn

---

## 3. Approach 1: GARCH(1,1) Baseline (Statistical)

### When to use
- When you want a quick baseline
- When interpretability matters
- When GPU is not available

### Implementation Steps

#### Step 1: Fetch 3+ years of Nifty daily returns

```python
import yfinance as yf
import numpy as np
import pandas as pd

# Fetch data
nifty = yf.download("^NSEI", period="3y", auto_adjust=True)
nifty["log_return"] = np.log(nifty["Close"] / nifty["Close"].shift(1))
nifty = nifty.dropna()

# Convert to percentage returns for GARCH
returns = nifty["log_return"] * 100
```

#### Step 2: Fit GARCH(1,1) model

```python
from arch import arch_model

# Split into train/test
train_size = int(len(returns) * 0.8)
train_returns = returns[:train_size]
test_returns = returns[train_size:]

# Fit GARCH(1,1)
garch_model = arch_model(train_returns, vol="Garch", p=1, q=1,
                         dist="normal")
garch_fitted = garch_model.fit(update_freq=5, disp="off")

print(garch_fitted.summary())
```

#### Step 3: Forecast volatility

```python
# 1-step-ahead forecast
forecasts = garch_fitted.forecast(horizon=1, start=train_size)
predicted_vol = np.sqrt(forecasts.variance.iloc[:, 0])  # Convert variance to std

# Convert to annualized IV (multiply by sqrt(252))
predicted_iv = predicted_vol * np.sqrt(252)

# Compare with actual IV from options chain
actual_iv = test_data["impliedVolatility"]  # from your options dataset
```

#### Step 4: Evaluate

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error

mae = mean_absolute_error(actual_iv, predicted_iv)
rmse = np.sqrt(mean_squared_error(actual_iv, predicted_iv))
print(f"GARCH IV Forecast — MAE: {mae:.2f}%, RMSE: {rmse:.2f}%")
```

---

## 4. Approach 2: LSTM Volatility Model (Deep Learning) — RECOMMENDED

### Why LSTM over GARCH?
| Factor | GARCH | LSTM |
|--------|-------|------|
| Captures non-linear patterns | ❌ Linear | ✅ Non-linear |
| Uses multiple features | ❌ Returns only | ✅ Returns, OI, PCR, volume |
| Learns from options chain | ❌ No | ✅ Yes (historical IV values) |
| Adapts to regime changes | ❌ Slow | ✅ Fast |

### Architecture

```
Input: (batch_size, sequence_length=20, n_features=8)
         │
    ┌────▼─────────────────────────────────┐
    │  LSTM(64, return_sequences=True)      │  ← learn temporal patterns
    │  Dropout(0.2)                         │  ← prevent overfitting
    │  LSTM(32, return_sequences=False)     │  ← final encoding
    │  Dropout(0.2)                         │
    │  Dense(16, ReLU)                      │
    │  Dense(1)                             │  ← predicted IV change (%)
    └──────────────────────────────────────┘
```

### Implementation Steps

#### Step 1: Build the feature dataset

Create a new Colab notebook `volatility_forecast_colab.ipynb`.

```python
import yfinance as yf
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Fetch Nifty data
nifty = yf.download("^NSEI", period="3y", auto_adjust=True)
nifty["log_return"] = np.log(nifty["Close"] / nifty["Close"].shift(1))
nifty["range"] = (nifty["High"] - nifty["Low"]) / nifty["Close"]
nifty["volume_change"] = nifty["Volume"].pct_change()

# Features per day
feature_df = pd.DataFrame(index=nifty.index)
feature_df["log_return"] = nifty["log_return"]
feature_df["daily_range"] = nifty["range"]
feature_df["volume_change"] = nifty["volume_change"]
feature_df["abs_return"] = nifty["log_return"].abs()

# Rolling features (past 5 days)
feature_df["ret_vol_5d"] = nifty["log_return"].rolling(5).std() * np.sqrt(252)
feature_df["ret_vol_21d"] = nifty["log_return"].rolling(21).std() * np.sqrt(252)

# Drop NaN from rolling calcs
feature_df = feature_df.dropna()
```

#### Step 2: Create the target — IV change

You need to align this with actual IV data from the options chain:

```python
# Load your existing options chain data from Phase 1
# options_df has columns: date, strike, expiry, impliedVolatility, ...

# For each strike/expiry pair, compute day-over-day IV change
options_df = options_df.sort_values(["strike", "expiry", "date"])
options_df["iv_change"] = options_df.groupby(["strike", "expiry"])["impliedVolatility"].diff()

# Merge with feature data
merged = pd.merge(
    feature_df.reset_index(),
    options_df[["date", "strike", "impliedVolatility", "iv_change"]],
    on="date",
    how="inner"
)

# Final features for LSTM
FEATURES = [
    "log_return",
    "daily_range",
    "volume_change",
    "abs_return",
    "ret_vol_5d",
    "ret_vol_21d",
    "impliedVolatility",  # current IV level
]
TARGET = "iv_change"  # what we want to predict

X = merged[FEATURES].values
y = merged[TARGET].values
```

#### Step 3: Create sequences (sliding window)

```python
SEQ_LEN = 20  # Look back 20 trading days (≈ 1 month)

def create_sequences(X, y, seq_len):
    Xs, ys = [], []
    for i in range(len(X) - seq_len):
        Xs.append(X[i : i + seq_len])
        ys.append(y[i + seq_len])  # predict the NEXT day's IV change
    return np.array(Xs), np.array(ys)

# Scale features
scaler_X = StandardScaler()
X_scaled = scaler_X.fit_transform(X)

# Create sequences
X_seq, y_seq = create_sequences(X_scaled, y, SEQ_LEN)

# Train/val/test split (70/15/15)
n = len(X_seq)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

X_train, y_train = X_seq[:train_end], y_seq[:train_end]
X_val, y_val = X_seq[train_end:val_end], y_seq[train_end:val_end]
X_test, y_test = X_seq[val_end:], y_seq[val_end:]

print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
```

#### Step 4: Define and train LSTM model

```python
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

model = keras.Sequential([
    layers.Input(shape=(SEQ_LEN, X_train.shape[2])),

    layers.LSTM(64, return_sequences=True),
    layers.Dropout(0.2),

    layers.LSTM(32, return_sequences=False),
    layers.Dropout(0.2),

    layers.Dense(16, activation="relu"),
    layers.Dense(1, name="iv_change_output"),
], name="LSTM_IV_Forecaster")

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="mse",
    metrics=["mae"],
)

callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=15,
        restore_best_weights=True, verbose=1
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=7,
        min_lr=1e-6, verbose=1
    ),
    keras.callbacks.ModelCheckpoint(
        "iv_forecast_best.keras",
        monitor="val_loss", save_best_only=True, verbose=0
    ),
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=200,
    batch_size=32,
    callbacks=callbacks,
    verbose=1,
)
```

#### Step 5: Evaluate

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

y_pred = model.predict(X_test, verbose=0).flatten()

# Evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"=== LSTM IV Change Forecast ===")
print(f"MAE  : {mae:.4f}% (avg IV prediction error)")
print(f"RMSE : {rmse:.4f}%")
print(f"R²   : {r2:.4f}")

# Directional accuracy (did IV go up or down?)
direction_accuracy = np.mean((np.sign(y_pred) == np.sign(y_test))) * 100
print(f"Directional Accuracy: {direction_accuracy:.1f}%")
```

#### Step 6: Save artifacts

```python
import pickle

# Save model
model.save("iv_forecast_model.keras")

# Save scaler
with open("iv_scaler.pkl", "wb") as f:
    pickle.dump(scaler_X, f)

# Save feature columns
with open("iv_feature_columns.pkl", "wb") as f:
    pickle.dump(FEATURES, f)

print("Saved: iv_forecast_model.keras, iv_scaler.pkl, iv_feature_columns.pkl")
```

---

## 5. Local Inference Module: `src/iv_forecast.py`

Create this file to load the trained model and predict IV change locally.

```python
"""
iv_forecast.py – Load the LSTM volatility model and predict IV change.

The model predicts how implied volatility will CHANGE (%) from its
current level, given the last 20 trading days of market data.
"""

import pickle
from pathlib import Path
import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = _ROOT / "model"

SEQ_LEN = 20

# Lazy-loaded singletons
_model = None
_scaler = None
_feature_columns = None


def _load_artifacts():
    global _model, _scaler, _feature_columns

    if _model is None:
        import tensorflow as tf
        from tensorflow import keras

        model_path = MODEL_DIR / "iv_forecast_model.keras"
        scaler_path = MODEL_DIR / "iv_scaler.pkl"
        features_path = MODEL_DIR / "iv_feature_columns.pkl"

        if not model_path.exists():
            raise FileNotFoundError(
                f"iv_forecast_model.keras not found in {MODEL_DIR}"
            )

        _model = keras.models.load_model(model_path)

        with open(scaler_path, "rb") as f:
            _scaler = pickle.load(f)
        with open(features_path, "rb") as f:
            _feature_columns = pickle.load(f)

    return _model, _scaler, _feature_columns


def build_feature_vector(history_df: pd.DataFrame) -> np.ndarray:
    """
    Build feature vector from the last 20 days of market data.

    Parameters
    ----------
    history_df : pd.DataFrame
        Must contain: Close, High, Low, Volume columns
        Should have at least SEQ_LEN rows.

    Returns
    -------
    np.ndarray of shape (1, SEQ_LEN, n_features)
    """
    df = history_df.tail(SEQ_LEN).copy()

    # Compute the same features as during training
    df["log_return"] = np.log(df["Close"] / df["Close"].shift(1))
    df["daily_range"] = (df["High"] - df["Low"]) / df["Close"]
    df["volume_change"] = df["Volume"].pct_change()
    df["abs_return"] = df["log_return"].abs()
    df["ret_vol_5d"] = df["log_return"].rolling(5).std() * np.sqrt(252)
    df["ret_vol_21d"] = df["log_return"].rolling(21).std() * np.sqrt(252)

    # Current IV (needs to be the last known IV for the target strike)
    # This must be provided separately or fetched from options chain
    # df["impliedVolatility"] = ...

    df = df.dropna()

    # Select and scale features
    _, scaler, feature_cols = _load_artifacts()
    X = df[feature_cols].values[-SEQ_LEN:]  # last SEQ_LEN rows
    X_scaled = scaler.transform(X)

    # Reshape to (1, SEQ_LEN, n_features)
    return X_scaled[np.newaxis, ...]


def predict_iv_change(history_df: pd.DataFrame) -> float:
    """
    Predict the change in implied volatility (%).

    Parameters
    ----------
    history_df : pd.DataFrame
        DataFrame with at least SEQ_LEN rows of market history.

    Returns
    -------
    float – predicted IV change in percentage points (e.g., 2.3 means +2.3%)
    """
    model, _, _ = _load_artifacts()
    X = build_feature_vector(history_df)
    pred = model.predict(X, verbose=0)
    return float(pred.flat[0])


def predict_iv(history_df: pd.DataFrame, current_iv: float) -> float:
    """
    Predict the absolute IV value.

    Parameters
    ----------
    history_df  : pd.DataFrame – market history
    current_iv  : float – current implied volatility (%)

    Returns
    -------
    float – predicted IV = current_iv + predicted_change
    """
    change = predict_iv_change(history_df)
    return current_iv + change
```

---

## 6. Integration with Streamlit Dashboard

Modify [`app.py`](app.py) to add the IV forecast mode:

```python
# In app.py sidebar — add mode selector
mode = st.radio(
    "IV Input Mode",
    ["Manual IV (current)", "Auto-forecast IV (Objective b)"],
)

if mode == "Auto-forecast IV (Objective b)":
    # Show current Nifty chart for context
    st.caption("Using last 20 days of Nifty data to forecast IV change...")

    # Load historical data
    from src.chart import _load_ohlcv
    hist_df = _load_ohlcv()

    # Get current IV from NSE option chain (or use fallback)
    current_iv = st.number_input("Current IV (%)", value=15.0)

    # Predict IV change
    from src.iv_forecast import predict_iv_change
    try:
        iv_change = predict_iv_change(hist_df)
        predicted_iv = current_iv + iv_change

        st.metric(
            "Forecasted IV",
            f"{predicted_iv:.2f}%",
            delta=f"{iv_change:+.2f}%",
        )

        # Override the IV slider value
        sigma = predicted_iv / 100.0

    except Exception as e:
        st.error(f"IV forecast failed: {e}")
        st.info("Falling back to manual IV input...")
        sigma = st.slider("Implied Volatility (%)", 1.0, 100.0, 15.0) / 100.0

else:
    # Original manual IV input
    sigma = st.slider("Implied Volatility (%)", 1.0, 100.0, 15.0) / 100.0
```

---

## 7. Evaluation: Does it improve premium prediction?

The key test: Does predicting IV first, then feeding it into the CNN-LSTM, give better premium predictions than just using the raw current IV?

```python
# Test both approaches on the test set
results = []

for sample in test_set:
    # Approach A: Use current IV directly
    premium_A = predict_premium_with_iv(sample["current_iv"])

    # Approach B: Predict IV change first
    predicted_iv = sample["current_iv"] + iv_model.predict(sample["history"])
    premium_B = predict_premium_with_iv(predicted_iv)

    results.append({
        "actual_premium": sample["actual_premium"],
        "premium_A": premium_A,  # without IV forecast
        "premium_B": premium_B,  # with IV forecast
    })

# Compare MAPE
mape_A = compute_mape([r["actual_premium"] for r in results],
                      [r["premium_A"] for r in results])
mape_B = compute_mape([r["actual_premium"] for r in results],
                      [r["premium_B"] for r in results])

print(f"Premium MAPE without IV forecast: {mape_A:.2f}%")
print(f"Premium MAPE with IV forecast:    {mape_B:.2f}%")
print(f"Improvement: {((mape_A - mape_B) / mape_A * 100):.1f}%")
```

---

## 8. Summary: Complete Implementation Checklist

| # | Task | File | Estimated Time |
|---|------|------|:-------------:|
| 1 | Create `volatility_forecast_colab.ipynb` with data fetch | New Colab notebook | 30 min |
| 2 | Build feature engineering pipeline (returns, range, OI, PCR) | Colab notebook | 30 min |
| 3 | Create sequences and train/test split | Colab notebook | 15 min |
| 4 | Train GARCH(1,1) baseline | Colab notebook | 15 min |
| 5 | Train LSTM volatility model | Colab notebook | 30 min |
| 6 | Evaluate and compare GARCH vs LSTM | Colab notebook | 15 min |
| 7 | Save model artifacts (`iv_forecast_model.keras`, `iv_scaler.pkl`, `iv_feature_columns.pkl`) | Colab notebook | 5 min |
| 8 | Create `src/iv_forecast.py` — local inference module | [`src/iv_forecast.py`](src/iv_forecast.py) | 30 min |
| 9 | Add IV forecast mode to Streamlit dashboard | [`app.py`](app.py) | 30 min |
| 10 | Run end-to-end test: IV forecast → premium prediction | Dashboard | 15 min |
| 11 | Measure improvement: premium MAPE with vs without IV forecast | Dashboard | 15 min |

**Total: ~3.5 hours**

---

## 9. Architecture Diagram (Final)

```
┌─────────────────────────────────────────────────────────────────────┐
│                      COMPLETE SYSTEM ARCHITECTURE                    │
│                          (All 4 Objectives)                          │
└─────────────────────────────────────────────────────────────────────┘

                           ┌─────────────────┐
                           │  NSE Live Feed   │ ◄──── Phase 7
                           │  (WebSocket/API) │
                           └────────┬────────┘
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────────┐
│                     DATA PREPARATION (Phase 1)                        │
│  OHLCV + Options Chain → Feature Engineering → Greeks → Normalize    │
└──────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────────┐     ┌─────────────────────────────────────────┐
│  LSTM IV Forecaster  │     │      CNN-LSTM Premium Model             │
│  (Objective b)       │     │      (Objective c)                      │
│                      │     │                                           │
│  Input: last 20 days │     │  Input: (SEQ_LEN=10, 8 features)         │
│  Features: returns,  │     │  Features: Δ, Γ, Θ, ν, TTE, IV, OI, S   │
│  range, volume, OI,  │     │  Target: Premium (₹)                     │
│  PCR, current IV     │     │                                           │
│  Target: IV change % │     │                                           │
└──────────┬───────────┘     └──────────┬──────────────────────────────┘
           │                            │
           ▼                            │
   Predicted IV ─────────────────────────┤
   (current IV + change)                 │
                                         ▼
                               ┌─────────────────────┐
                               │  Predicted Premium   │
                               │       (₹)            │
                               └──────────┬──────────┘
                                          │
                                          ▼
┌──────────────────────────────────────────────────────────────────────┐
│                     STREAMLIT DASHBOARD (Phase 5)                     │
│  ┌─────────────┐  ┌──────────────┐  ┌──────────────────────────────┐ │
│  │ Greeks Table │  │  Premium +   │  │  Reasoning Panel             │ │
│  │ (Objective a)│  │  B-S Compare │  │  (Moneyness, Greeks, IV,     │ │
│  │              │  │ (Objective d)│  │   OI, gap analysis)          │ │
│  └─────────────┘  └──────────────┘  └──────────────────────────────┘ │
│  ┌─────────────┐  ┌──────────────┐  ┌──────────────────────────────┐ │
│  │ Candlestick │  │ Payoff       │  │  Performance Metrics         │ │
│  │ Chart       │  │ Diagram      │  │  (MSE, MAE, MAPE, R²)        │ │
│  └─────────────┘  └──────────────┘  └──────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────────┘