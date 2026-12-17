# Objective 2 (b) · Phase 2b — Per-strike IV-change model (secondary target)

> **Objective:** *"To apply deep learning approach to calculate change in implied volatility in the premium values of the strike price."*

| | |
|---|---|
| **Plan reference** | `plan.md` → Phase 6B (secondary target, see [phase0](../phase0/phase0.md)) |
| **Status** | **Done — the deep model beats the naive baseline** |

## What we did

1. Recovered **per-strike implied volatility** with a **vectorised** Black-Scholes
   inversion (60-iteration bisection, validated to ~3e-10 against `py_vollib`), for
   every contract with **3–120 days** to expiry, **|moneyness| ≤ 10%** and **OI > 0**.
2. Built the **per-strike panel**: for each `(type, strike, expiry)` contract with
   consecutive trading days, `target = IVₜ₊₁ − IVₜ` plus 10 features (own IV,
   `dIV_past`, richness `iv_dev`, moneyness, days, CE/PE, and market returns/vol).
   → **207,919** liquid rows.
3. Trained a **deep cross-sectional MLP** `Dense(128 → 64 → 32 → 1)` with dropout and
   early stopping (sequences were not viable — weekly contracts live only ~5 days).
4. Evaluated on a **time-based** 80/20 split (test = most recent 20% of dates),
   against the random walk and a ridge baseline.

## Results (time-based test, 43,291 rows)

| Model | MAE (pp) | RMSE (pp) | R² | Direction hit |
|---|---|---|---|---|
| Random walk (`Δ = 0`) | **3.031** | 7.367 | 0.000 | — |
| Ridge (linear) | 3.370 | 6.651 | +0.185 | 0.52 |
| **Deep MLP** | 3.203 | **6.545** | **+0.210** | **0.56** |

## Findings

- **The deep model beats the random walk**: it explains **~21% of the per-strike
  IV-change variance** (R² = 0.210), cuts **RMSE by 11%**, and gets the **direction
  right 56%** of the time.
- It also **beats the linear ridge** (R² 0.185 → 0.210), so the network captures
  non-linear interactions beyond plain mean reversion.
- The exploitable structure is **mean reversion in the IV level** (`iv`, `dIV_past`),
  **relative richness** (`iv ‑ iv_atm`), and the **moneyness / days-to-expiry** smile.
- MAE is marginally worse than the random walk because the target is **fat-tailed**
  (many near-zero changes); for that distribution RMSE / R² / direction are the
  meaningful metrics.
- The **liquidity filter (`OI > 0`) was decisive**: it cut the target std 8.55 → 7.52
  and strengthened mean reversion from −0.22 → −0.33.

## Why per-strike works where the daily aggregate did not

- **~208,000 samples** vs ~311 daily sequences — enough for a deep model to learn.
- The per-strike target carries **cross-sectional structure** (moneyness, term,
  richness) that the single ATM series throws away.

## Files / evidence

| Artifact | Location |
|---|---|
| Notebook (phase 2b cells) | `volatility_forecast_colab.ipynb` |
| Per-strike panel (regenerable) | `data/iv_panel_per_strike.parquet` |
| Model + scaler | `model/iv_perstrike_model.keras`, `model/iv_perstrike_scaler.pkl` |
| Metrics | `model/iv_perstrike_metrics.json` |
| Training + fit plot | `model/iv_perstrike_plot.png` |
| Local pre-Colab harness | [`../tests/test_colab_volatility.py`](../tests/test_colab_volatility.py) |

## Verification

`.venv/Scripts/python test_colab_volatility.py` → **PASSED** (vectorised IV inversion,
panel build, MLP train, baseline comparison and artifact export all run locally).
