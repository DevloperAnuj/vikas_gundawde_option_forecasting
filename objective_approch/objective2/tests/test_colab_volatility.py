"""
test_colab_volatility.py – Local pre-Colab smoke test for the volatility notebook.

Objective 2 (b). Runs every cell of volatility_forecast_colab.ipynb with Colab-only
bits mocked (shell/magic lines, google.colab) and the real parquet + 5y history copied
into the run dir. Everything else — IV inversion, GARCH fit, LSTM/MLP training,
metrics — runs for real.

Run from anywhere (the script locates the project root itself):

    .venv/Scripts/python objective_approch/objective2/tests/test_colab_volatility.py
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]      # repo root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from colab_harness import run_notebook  # noqa: E402
NB = ROOT / "volatility_forecast_colab.ipynb"
WORKDIR = ROOT / ".colab_local_run_vol"
INPUTS = [ROOT / "data" / "nifty_options_real.parquet",
          ROOT / "data" / "nifty_hist_5y.csv"]


def main() -> int:
    if WORKDIR.exists():
        shutil.rmtree(WORKDIR)
    WORKDIR.mkdir(parents=True)
    for src in INPUTS:
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copy(src, WORKDIR / src.name)

    ns = run_notebook(NB, workdir=WORKDIR, replace=[("epochs=200", "epochs=2")])

    # 1. constant-maturity ATM IV series built by inversion
    iv = ns["iv"]
    assert len(iv) > 100, len(iv)
    assert (iv["iv_atm"] > 0).all()
    assert iv["iv_change"].notna().sum() > 100

    # 2. GARCH(1,1) produced finite out-of-sample forecasts
    ev = ns["ev"]
    assert len(ev) > 100
    assert ns["alpha"] + ns["beta"] < 1.0, ns["alpha"] + ns["beta"]
    assert ev["garch_ann_vol"].between(0, 200).all()

    # 3. artifacts written
    for fname in ["iv_series_atm.csv", "garch_metrics.json", "volatility_history.png",
                  "iv_forecast_model.keras", "iv_scaler.pkl",
                  "iv_forecast_metrics.json", "iv_training_history.png",
                  "iv_panel_per_strike.parquet", "iv_perstrike_model.keras",
                  "iv_perstrike_scaler.pkl", "iv_perstrike_metrics.json",
                  "iv_perstrike_plot.png"]:
        f = WORKDIR / fname
        assert f.exists() and f.stat().st_size > 0, f"missing/empty artifact: {fname}"

    m = json.loads((WORKDIR / "garch_metrics.json").read_text())
    assert m["phase"] == "objective2-phase1-garch", m["phase"]
    assert m["iv_change"]["rw"]["n"] > 100
    for key in ("rw", "garch_raw", "garch_calibrated"):
        assert np.isfinite(m["iv_change"][key]["rmse"]), (key, m["iv_change"][key])

    print("\n[test] PASSED")
    print(f"[test] IV days={len(iv)}  eval days={len(ev)}  "
          f"alpha={ns['alpha']:.3f} beta={ns['beta']:.3f}")
    for k, v in m["iv_change"].items():
        print(f"[test]   P1 IV-change {k:18s} MAE={v['mae']:.3f} "
              f"RMSE={v['rmse']:.3f} hit={v['direction_hit']:.2f}")
    print(f"[test]   corr(IV, GARCH vol)={m['vol_level']['corr_iv_vs_garch']:.3f}")

    # 4. phase-2 LSTM IV-change model + same-window comparison
    pm = json.loads((WORKDIR / "iv_forecast_metrics.json").read_text())
    assert pm["phase"] == "objective2-phase2-lstm", pm["phase"]
    assert pm["n_test"] > 10, pm["n_test"]
    for key in ("lstm", "rw", "ar1", "garch"):
        assert np.isfinite(pm["test"][key]["rmse"]), (key, pm["test"][key])
    print("\n[test] phase 2 — LSTM on the held-out window:")
    for k, v in pm["test"].items():
        print(f"[test]   {k:10s} MAE={v['mae']:.3f} RMSE={v['rmse']:.3f} "
              f"hit={v['direction_hit']:.2f}")

    # 5. phase-2b per-strike deep model
    pm2 = json.loads((WORKDIR / "iv_perstrike_metrics.json").read_text())
    assert pm2["phase"] == "objective2-phase2b-perstrike", pm2["phase"]
    assert pm2["test"]["mlp"]["n"] > 100, pm2["test"]["mlp"]
    for key in ("rw", "ridge", "mlp"):
        assert np.isfinite(pm2["test"][key]["r2"]), (key, pm2["test"][key])
    print("\n[test] phase 2b — per-strike deep model:")
    for k, v in pm2["test"].items():
        print(f"[test]   {k:6s} MAE={v['mae']:.3f} RMSE={v['rmse']:.3f} "
              f"R2={v['r2']:+.3f} hit={v['direction_hit']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
