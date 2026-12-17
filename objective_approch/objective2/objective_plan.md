# Objective 2 (b) — Plan

**Objective:** *Calculate change in implied volatility in the premium values of the strike price.*

Plan reference: [`plan.md`](../../plan.md) → Phase 6 (6A / 6B / 6C), renumbered below.

## Phases

| Phase | Focus | Plan ref | Status |
|-------|-------|----------|--------|
| [phase0](phase0/phase0.md) | Scope & data reality (IV series, targets, decisions) | P6 | Done |
| [phase1](phase1/phase1.md) | GARCH volatility baseline | P6A | Done |
| [phase2](phase2/phase2.md) | LSTM IV-change model | P6B | Done (null result) |
| [phase2b](phase2b/phase2b.md) | Per-strike IV-change model (secondary target) | P6B | Done |
| [phase3](phase3/phase3.md) | Integrated IV → premium pipeline | P6C | Done |

## Order / dependencies

```
phase1 (GARCH baseline, 5y returns)
   └── phase2  (daily ATM LSTM  — null result)
   └── phase2b (per-strike MLP   — beats random walk)
          └── phase3 (src/iv_forecast.py + dashboard Mode B)
                 └── feeds objective 1 & 3 premium model
```

## Scope decisions (see [phase0](phase0/phase0.md))

- **IV is derived, not fetched** — the real bhavcopy carries no IV column; IV is
  recovered by inverting Black-Scholes (same method validated for objective 1).
- **Primary target:** daily **constant-maturity (~30d) ATM IV change** (cleaner
  than nearest-expiry, which is distorted by weekly rollover). **Secondary:**
  per-strike `diff(IV)` inside `(strike, expiry, type)` — the literal synopsis
  wording.
- **Baseline:** GARCH(1,1) via the `arch` package (added to `requirements.txt`).
- **Data:** real parquet (494 days, 590k consecutive transitions) + `data/nifty_hist_5y.csv`
  (1,233 rows) for the GARCH returns; evaluate both models on the shared 2y window.

## Deliverables

- `volatility_forecast_colab.ipynb`
- `model/iv_forecast_model.keras`, `model/iv_scaler.pkl`
- `src/iv_forecast.py`
- `test_colab_volatility.py` (local pre-Colab harness, per AGENTS.md) → `objective_approch/objective2/tests/`
