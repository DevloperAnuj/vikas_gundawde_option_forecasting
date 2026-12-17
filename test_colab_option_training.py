"""
test_colab_option_training.py – Local end-to-end smoke test for the training notebook.

Runs every cell of option_trading_colab_training.ipynb with Colab-only bits mocked
(shell/magic lines, google.colab.files) and real code (yfinance, synthetic data,
Greeks, model build/fit/eval/export) executed for real. Epochs are reduced only to
keep the smoke test fast; the notebook itself is left untouched.

    .venv/Scripts/python test_colab_option_training.py
"""

import json
import shutil
from pathlib import Path

from colab_harness import run_notebook

ROOT = Path(__file__).resolve().parent
NB = ROOT / "option_trading_colab_training.ipynb"
WORKDIR = ROOT / ".colab_local_run"
REAL_PARQUET = ROOT / "data" / "nifty_options_real.parquet"


def main() -> int:
    if WORKDIR.exists():
        shutil.rmtree(WORKDIR)

    # Exercise the real-data path if the bhavcopy dataset is present.
    WORKDIR.mkdir(parents=True, exist_ok=True)
    if REAL_PARQUET.exists():
        shutil.copy(REAL_PARQUET, WORKDIR / "nifty_options_real.parquet")

    ns = run_notebook(NB, workdir=WORKDIR, replace=[("epochs=200", "epochs=2")])

    # 1. data source + time-value target (objective (a))
    if REAL_PARQUET.exists():
        assert ns.get("DATA_SOURCE") == "real", ns.get("DATA_SOURCE")

    # 2. time-value target (objective (a))
    assert ns["TARGET_COL"] == "time_value", ns["TARGET_COL"]
    assert "time_value" not in ns["FEATURE_COLS"]  # target is not an input feature

    # 2. sequences must be built per (strike, expiry) group, not the global fallback
    assert ns.get("all_X"), "per-group sequence building failed -> fell back to global window"
    assert ns["X_seq"].ndim == 3 and ns["X_seq"].shape[1] == ns["SEQ_LEN"]

    # 3. artifacts written for the dashboard
    for fname in ("option_model.keras", "scaler.pkl", "feature_columns.pkl",
                  "model_meta.json", "training_history.png"):
        f = WORKDIR / fname
        assert f.exists() and f.stat().st_size > 0, f"missing/empty artifact: {fname}"

    meta = json.loads((WORKDIR / "model_meta.json").read_text())
    assert meta["target"] == "time_value", meta
    assert meta["seq_len"] == ns["SEQ_LEN"] == 10

    # 4. metrics must be finite (masked MAPE, not the near-zero-target blow-up)
    assert ns["mape_dl"] < 500 and ns["mape_lr"] < 500, (ns["mape_dl"], ns["mape_lr"])

    # 4. context: expects data/nse_option_chain_snapshot.csv only if we wire it in later
    print("\n[test] PASSED")
    print(f"[test] X_seq={ns['X_seq'].shape}  seq groups={len(ns['all_X'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
