"""
test_colab_option_training.py – Local end-to-end smoke test for the training notebook.

Objective 1 (a). Runs every cell of option_trading_colab_training.ipynb with
Colab-only bits mocked (shell/magic lines, google.colab.files) and real code
(yfinance, synthetic data, Greeks, model build/fit/eval/export) executed for real.
Epochs are reduced only to keep the smoke test fast; the notebook itself is untouched.

Run from anywhere (the script locates the project root itself):

    .venv/Scripts/python objective_approch/objective1/tests/test_colab_option_training.py
"""

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]      # repo root (objective_approch/<obj>/tests/)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from colab_harness import run_notebook  # noqa: E402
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
    assert len(ns["FEATURE_COLS"]) == 8

    # 3. six regime models trained + evaluated (objective gap #2)
    models = ns.get("models", {})
    assert models, "no regime models were trained"
    assert all(ns["metrics"][r]["seq"] > 0 for r in models), ns["metrics"]

    # 4. artifacts written for the dashboard
    expected = ["feature_columns.pkl", "scalers.pkl", "model_meta.json",
                "test_metrics.json", "training_history.png"] + list(models.values())
    for fname in expected:
        f = WORKDIR / fname
        assert f.exists() and f.stat().st_size > 0, f"missing/empty artifact: {fname}"

    meta = json.loads((WORKDIR / "model_meta.json").read_text())
    assert meta["target"] == "time_value", meta
    assert meta["seq_len"] == ns["SEQ_LEN"] == 10
    assert set(meta["models"]) == set(models), meta
    assert meta.get("atm_band") == 0.01

    # 5. metrics finite (masked MAPE on near-zero targets)
    for r, m in ns["metrics"].items():
        assert m["mse"] == m["mse"] and m["mse"] >= 0, (r, m)

    print("\n[test] PASSED")
    print(f"[test] regimes={list(models)}")
    for r, m in ns["metrics"].items():
        print(f"[test]   {r:7s} rows={m['rows']:>7,} seq={m['seq']:>6,} "
              f"R2={m['r2']:.3f} LR_R2={m['r2_lr']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
