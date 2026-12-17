"""
predictor.py – Load the CNN-LSTM model and run single-point inference.

The CNN-LSTM was trained on sequences of length SEQ_LEN.  For single-point
inference (user supplies today's market conditions) we replicate the feature
vector across SEQ_LEN time-steps, which is a well-accepted approximation when
no historical window is available.
"""

import json
from pathlib import Path
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = _ROOT / "model"
META_PATH = MODEL_DIR / "model_meta.json"

# Must match the sequence length used during training (set in Colab notebook).
SEQ_LEN = 10

_models: dict = {}  # lazy cache: regime -> loaded keras model


def _meta() -> dict:
    if META_PATH.exists():
        return json.loads(META_PATH.read_text())
    return {}


def model_target() -> str:
    """What the loaded model predicts: 'time_value' (objective (a)) or 'premium'."""
    return _meta().get("target", "time_value")


def regimes() -> dict:
    """Map of regime key -> model filename (e.g. {'CE_ATM': 'option_model_CE_ATM.keras'})."""
    return _meta().get("models", {})


def atm_band() -> float:
    """Relative |S-K| half-width defining the ATM regime (must match training)."""
    return float(_meta().get("atm_band", 0.01))


def _model_path(regime: str | None):
    mapping = regimes()
    if not mapping:
        raise FileNotFoundError(
            f"model_meta.json with a 'models' map not found in {MODEL_DIR}. "
            "Download the six regime models + meta from Colab."
        )
    if regime not in mapping:
        raise KeyError(f"Unknown regime {regime!r}; expected one of {sorted(mapping)}.")
    return MODEL_DIR / mapping[regime]


def _load_model(regime: str | None = None):
    path = _model_path(regime)
    key = path.name
    if key not in _models:
        if not path.exists():
            raise FileNotFoundError(
                f"{path.name} not found in {MODEL_DIR}. "
                "Please download it from Colab and place it in model/."
            )
        # Import here so TF is not loaded until actually needed
        import tensorflow as tf  # noqa: F401 – side-effects needed for .keras
        from tensorflow import keras
        _models[key] = keras.models.load_model(path)
    return _models[key]


def predict_premium(normalized_features: np.ndarray, regime: str | None = None) -> float:
    """
    Run the model for a regime. Returns its raw target, i.e. time value when
    model_meta.json says target='time_value', otherwise premium.

    Parameters
    ----------
    normalized_features : np.ndarray of shape (1, n_features)
        Output of utils.normalize_input().
    regime : str, optional
        Regime key (e.g. 'CE_ATM'); selects one of the six per-regime models
        listed in model_meta.json.

    Returns
    -------
    float – raw model output (time value, or premium for a legacy model).
    """
    model = _load_model(regime)

    # Build a (1, SEQ_LEN, n_features) tensor by repeating the snapshot.
    # This simulates a stationary window – adequate for demonstration.
    seq = np.tile(normalized_features, (SEQ_LEN, 1))   # (SEQ_LEN, n_features)
    seq = seq[np.newaxis, ...]                          # (1, SEQ_LEN, n_features)

    pred = model.predict(seq, verbose=0)
    return float(pred.flat[0])
