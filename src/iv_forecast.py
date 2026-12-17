"""
iv_forecast.py – Objective 2 (b): predict the next-day change in implied volatility.

Loads the per-strike MLP (`model/iv_perstrike_model.keras` +
`model/iv_perstrike_scaler.pkl`) and predicts the change in IV (percentage points)
for a contract from its current IV and the market context. The predicted change is
added to the current IV and fed to the premium CNN-LSTM (dashboard "Mode B").
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = _ROOT / "model"
DATA_DIR = _ROOT / "data"

_META_PATH = MODEL_DIR / "iv_perstrike_metrics.json"
_MODEL = None
_SCALER = None
_META = None
_CTX = None

# Feature order must match training (stored in the metrics json).
FEATURES = ["iv", "dIV_past", "mon", "days", "log_return", "ret_vol_21d",
            "iv_atm", "ce", "iv_dev", "log_dte"]


def _load():
    """Lazily load the per-strike model, scaler and metadata."""
    global _MODEL, _SCALER, _META
    if _MODEL is None:
        if not _META_PATH.exists():
            raise FileNotFoundError(
                f"{_META_PATH.name} not found in {MODEL_DIR}. "
                "Run volatility_forecast_colab.ipynb and download the artifacts."
            )
        _META = json.loads(_META_PATH.read_text())
        import pickle
        with open(MODEL_DIR / "iv_perstrike_scaler.pkl", "rb") as f:
            _SCALER = pickle.load(f)
        import tensorflow as tf  # noqa: F401 – side-effects needed for .keras
        from tensorflow import keras
        _MODEL = keras.models.load_model(MODEL_DIR / "iv_perstrike_model.keras")
    return _MODEL, _SCALER, _META


def latest_market_context() -> dict:
    """Latest market features from the committed data (cached per process)."""
    global _CTX
    if _CTX is None:
        ctx = {"log_return": 0.0, "ret_vol_21d": 15.0, "iv_atm": 14.0, "dIV_atm": 0.0}
        try:
            hist = pd.read_csv(DATA_DIR / "nifty_hist_5y.csv", parse_dates=["Date"]).set_index("Date")
            lr = np.log(hist["Close"] / hist["Close"].shift(1))
            ctx["log_return"] = float(lr.iloc[-1])
            ctx["ret_vol_21d"] = float(lr.rolling(21).std().iloc[-1] * np.sqrt(252))
        except Exception:  # noqa: BLE001 – context is best-effort
            pass
        try:
            ivs = pd.read_csv(DATA_DIR / "iv_series_atm.csv", index_col=0, parse_dates=True)["iv_atm"]
            ctx["iv_atm"] = float(ivs.iloc[-1])
            ctx["dIV_atm"] = float(ivs.diff().iloc[-1])
        except Exception:  # noqa: BLE001
            pass
        _CTX = ctx
    return _CTX


def predict_iv_change(iv: float, mon: float, days: float, is_call: bool,
                      dIV_past: float = 0.0, log_return: float | None = None,
                      ret_vol_21d: float | None = None, iv_atm: float | None = None) -> float:
    """
    Predict the next-day change in implied volatility (percentage points).

    Parameters
    ----------
    iv       : current implied volatility in percent (e.g. 15.0)
    mon      : moneyness = (strike − underlying) / underlying
    days     : calendar days to expiry
    is_call  : True for a call (CE), False for a put (PE)
    dIV_past : previous-day IV change (pp); default 0
    log_return / ret_vol_21d / iv_atm : market context; default to latest_market_context()
    """
    model, scaler, meta = _load()
    ctx = latest_market_context()
    if log_return is None:
        log_return = ctx["log_return"]
    if ret_vol_21d is None:
        ret_vol_21d = ctx["ret_vol_21d"]
    if iv_atm is None:
        iv_atm = ctx["iv_atm"]

    days = max(float(days), 1.0)
    row = [float(iv), float(dIV_past), float(mon), days, float(log_return),
           float(ret_vol_21d), float(iv_atm), 1.0 if is_call else 0.0,
           float(iv) - float(iv_atm), float(np.log(days))]
    X = scaler.transform(pd.DataFrame([row], columns=FEATURES))
    pred = float(model.predict(X, verbose=0).ravel()[0])
    return pred * float(meta["target_std"]) + float(meta["target_mean"])


def predict_updated_iv(iv: float, mon: float, days: float, is_call: bool,
                       **kwargs) -> tuple[float, float]:
    """Return (predicted IV change pp, updated IV percent) from the current IV."""
    change = predict_iv_change(iv, mon, days, is_call, **kwargs)
    return change, max(iv + change, 0.5)
