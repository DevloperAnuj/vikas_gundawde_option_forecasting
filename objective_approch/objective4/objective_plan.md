# Objective 4 (d) — Plan

**Objective:** *Compare the results with existing models by computing volatilities.*

Plan reference: [`plan.md`](../../plan.md) (Phases 2, 5, 8), renumbered below.

## Phases

| Phase | Focus | Plan ref | Status |
|-------|-------|----------|--------|
| [phase1](phase1/phase1.md) | Linear regression baseline | P2.8 | Done |
| [phase2](phase2/phase2.md) | Black-Scholes comparison | P2.9 / P5.5 | Done |
| [phase3](phase3/phase3.md) | Metrics & reporting | P8 | Done |

## Order / dependencies

```
phase1 (LinearRegression baseline, side-by-side metrics)
   └── phase2 (Black-Scholes reference + payoff + reasoning)
          └── phase3 (test_metrics.json -> dashboard, per-segment breakdown)
```

## Open items

- ✅ **`test_metrics.json` in the dashboard** — the *Model Performance* panel now loads
  and renders it (no placeholders).
- ✅ **Per-segment metrics** — all six CE/PE × ITM/ATM/OTM regimes reported.
- ✅ **Volatility-based comparison** — GARCH / random-walk vs the objective-2 deep IV
  model, plus the end-to-end premium MAPE (see [phase3](phase3/phase3.md)).
