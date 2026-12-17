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
MODEL_PATH = _ROOT / "model" / "option_model.keras"
META_PATH = _ROOT / "model" / "model_meta.json"

# Must match the sequence length used during training (set in Colab notebook).
SEQ_LEN = 10

_model = None  # lazy singleton


def _load_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"option_model.keras not found at {MODEL_PATH}. "
                "Please download it from Colab and place it in model/."
            )
        # Import here so TF is not loaded until actually needed
        import tensorflow as tf  # noqa: F401 – side-effects needed for .keras
        from tensorflow import keras
        _model = keras.models.load_model(MODEL_PATH)
    return _model


def model_target() -> str:
    """What the loaded model predicts: 'time_value' (objective (a)) or 'premium'."""
    if META_PATH.exists():
        return json.loads(META_PATH.read_text()).get("target", "premium")
    # ponytail: legacy artifact. Delete once model is retrained on time_value.
    return "premium"


def predict_premium(normalized_features: np.ndarray) -> float:
    """
    Run the model. Returns its raw target, i.e. time value when
    model_meta.json says target='time_value', otherwise premium.

    Parameters
    ----------
    normalized_features : np.ndarray of shape (1, n_features)
        Output of utils.normalize_input().

    Returns
    -------
    float – raw model output (time value, or premium for a legacy model).
    """
    model = _load_model()

    # Build a (1, SEQ_LEN, n_features) tensor by repeating the snapshot.
    # This simulates a stationary window – adequate for demonstration.
    seq = np.tile(normalized_features, (SEQ_LEN, 1))   # (SEQ_LEN, n_features)
    seq = seq[np.newaxis, ...]                          # (1, SEQ_LEN, n_features)

    pred = model.predict(seq, verbose=0)
    return float(pred.flat[0])
