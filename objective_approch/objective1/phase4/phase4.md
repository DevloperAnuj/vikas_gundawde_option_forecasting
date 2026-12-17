# Objective 1 (a) · Phase 4 — Dashboard: Greeks & time-value display

> **Objective:** *"To apply deep learning approach using option greeks as input to find approximate time value in the option premium."*

| | |
|---|---|
| **Plan reference** | `plan.md` → Phase 5 |
| **Status** | Done |

## What we did

- Sidebar takes S, K, T, r, IV, OI and option type; Greeks are auto-computed
  (toggle to enter them manually).
- Greeks shown as four metrics (Δ, Γ, Θ/day, ν per 1% IV).
- **Moneyness & Value** panel shows Intrinsic vs **Time Value** with bars — the
  exact quantity this objective asks the model to approximate.
- **Greeks Contribution** panel explains each Greek's rupee impact.

## Files / evidence

- `app.py` — Greeks row, prediction block, *Moneyness & Value* + *Greeks Contribution* panels.

## Verification

`streamlit run app.py`; changing inputs updates the prediction and the
time-value breakdown without shape or import errors.
