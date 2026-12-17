"""
utils.py – Artifact loading, Black-Scholes Greeks, and input normalisation.

Artifacts produced in Colab (scaler.pkl, feature_columns.pkl) must be present
in the model/ directory before this module is used.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = _ROOT / "model"

# ---------------------------------------------------------------------------
# Artifact helpers (lazy-loaded, cached per process)
# ---------------------------------------------------------------------------
_cache: dict = {}


def _load_artifacts():
    if "scalers" not in _cache:
        feature_path = MODEL_DIR / "feature_columns.pkl"
        scalers_path = MODEL_DIR / "scalers.pkl"
        scaler_path = MODEL_DIR / "scaler.pkl"  # legacy single-regime artifact

        if not feature_path.exists():
            raise FileNotFoundError(
                f"feature_columns.pkl not found in {MODEL_DIR}. "
                "Please download it from Colab and place it in model/."
            )

        import warnings
        from sklearn.exceptions import InconsistentVersionWarning
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InconsistentVersionWarning)
            with open(feature_path, "rb") as f:
                _cache["feature_columns"] = pickle.load(f)
            if scalers_path.exists():
                with open(scalers_path, "rb") as f:
                    _cache["scalers"] = pickle.load(f)  # dict: regime -> scaler
            elif scaler_path.exists():
                with open(scaler_path, "rb") as f:
                    _cache["scalers"] = {"__default__": pickle.load(f)}
            else:
                raise FileNotFoundError(
                    f"Neither scalers.pkl nor scaler.pkl found in {MODEL_DIR}."
                )

    return _cache["scalers"], _cache["feature_columns"]


# ---------------------------------------------------------------------------
# Black-Scholes Greeks
# ---------------------------------------------------------------------------

def black_scholes_greeks(S: float, K: float, T: float, r: float, sigma: float,
                         option_type: str = "c") -> dict:
    """
    Compute Black-Scholes Greeks.

    Parameters
    ----------
    S            : underlying spot price
    K            : strike price
    T            : time to expiry in years
    r            : risk-free rate (decimal, e.g. 0.065)
    sigma        : implied volatility (decimal, e.g. 0.18)
    option_type  : 'c' for call, 'p' for put

    Returns
    -------
    dict with keys: delta, gamma, theta, vega
    """
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}

    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    pdf_d1 = norm.pdf(d1)

    if option_type == "c":
        delta = norm.cdf(d1)
        theta = (
            -(S * pdf_d1 * sigma) / (2 * np.sqrt(T))
            - r * K * np.exp(-r * T) * norm.cdf(d2)
        ) / 365
    else:
        delta = norm.cdf(d1) - 1
        theta = (
            -(S * pdf_d1 * sigma) / (2 * np.sqrt(T))
            + r * K * np.exp(-r * T) * norm.cdf(-d2)
        ) / 365

    gamma = pdf_d1 / (S * sigma * np.sqrt(T))
    vega = S * pdf_d1 * np.sqrt(T) / 100  # per 1 % move in vol

    return {
        "delta": float(delta),
        "gamma": float(gamma),
        "theta": float(theta),
        "vega": float(vega),
    }


# ---------------------------------------------------------------------------
# Input normalisation
# ---------------------------------------------------------------------------

def normalize_input(user_dict: dict, regime: str | None = None) -> np.ndarray:
    """
    Convert a dict of user-supplied market features into a scaled numpy array.

    Parameters
    ----------
    user_dict : dict
        Keys must cover every column in feature_columns.pkl.
    regime : str, optional
        Regime key (e.g. 'CE_ATM') selecting the per-regime scaler. Falls back
        to the default/only scaler when absent (legacy single-model artifacts).

    Returns shape (1, n_features).
    """
    scalers, feature_columns = _load_artifacts()
    if isinstance(scalers, dict):
        scaler = scalers.get(regime) or scalers.get("__default__")
        if scaler is None:
            scaler = next(iter(scalers.values()))
    else:
        scaler = scalers
    df = pd.DataFrame([user_dict])[feature_columns]
    return scaler.transform(df.values)  # .values → numpy array, matches how scaler was fitted
