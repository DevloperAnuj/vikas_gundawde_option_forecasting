# Objective 4 (d) · Phase 2 — Black-Scholes comparison

> **Objective:** *"To compare the results with existing models by computing volatilities."*

| | |
|---|---|
| **Plan reference** | `plan.md` → Phase 2 step 2.9, Phase 5 step 5.5 |
| **Status** | Done |

## What we did

- Dashboard computes the Black-Scholes reference price in real time from the same
  inputs and shows `±X.X% vs B-S`.
- **Premium vs Strike** payoff diagram: B-S curve across 60 strikes with the
  CNN-LSTM prediction overlaid as a marker.
- "Why this price?" reasoning panel contrasts the model against B-S (IV regime,
  ATM effects, OI pressure, near-expiry dynamics).

## Files / evidence

- `app.py` — B-S metric, payoff diagram, reasoning panel.

## Verification

`streamlit run app.py`; the B-S reference and deviation render with no errors
and update with inputs.

## Caveat (resolved)

Phase 2 on its own compares against the B-S *price* and a linear baseline, so the
synopsis wording *"by computing volatilities"* was only partially satisfied at that
point. It is now closed: the volatility-model comparison (GARCH / random walk / deep
IV-change model) from objective 2 is reported in [phase3](phase3.md) and surfaced in
the dashboard.
