# Objective 1 (a) · Phase 6 — Greeks & IV source (settled)

> **Objective:** *"To apply deep learning approach using option greeks as input to find approximate time value in the option premium."*

| | |
|---|---|
| **Plan reference** | `objective_plan.md` → Open item "Greeks source" |
| **Status** | Settled |

## The issue

NSE's F&O bhavcopy exposes only `date, expiry, strike, optionType, lastPrice,
openInterest, underlying_close` — **no IV and no Greeks**. Since the objective
requires Greeks *as inputs*, both must be **derived** from the traded premium,
not read from a feed. Phase 1 flagged this as the last open item.

## Why this is sound (not a workaround)

**NIFTY index options are European-style and cash-settled.** Black-Scholes is
therefore the *theoretically correct* model for them — there is no American
early-exercise premium to correct for (unlike equity options). Computing Greeks
from Black-Scholes is also exactly what brokers and volatility surfaces do
internally.

Derivation chain: `lastPrice` → invert BS → **IV** → analytic BS → **Δ, Γ, Θ, ν**.

## Assumptions (documented, bounded)

1. **European exercise** — true for NIFTY options.
2. **Constant risk-free rate** `r = 0.065`.
3. **IV recovered by inversion** on the traded close, the standard
   `py_vollib::implied_volatility` solve.
4. Pricing uses the Nifty **spot close** as the underlying (not the
   futures/forward). For long tenors this can bias recovered IV slightly — see
   "optional strengthening".
5. **Self-consistency:** the *same* `black_scholes_greeks` produces features at
   training time and at inference time, so the model sees one consistent
   definition of "the Greeks".

## Validation

[`../tests/test_greeks.py`](../tests/test_greeks.py) (runnable, no framework):

| Check | Result |
|---|---|
| Analytic Greeks vs `py_vollib` — 90 cases (K × T × IV × type) | max diff **7.1e-15** |
| Put-call parity `C − P = S − K·e^−rT` | holds |
| IV round-trip (price → invert → IV) | max error **3.2e-11** |
| Invariants: call Δ∈[0,1], put Δ∈[−1,0], Γ>0, ν>0, ATM Θ<0 | hold |
| Degenerate inputs (`T ≤ 0`) | return 0, no crash |

This confirms the derivation **math** is exact; the only residual assumption is
*how* IV is recovered (item 3), which is the industry-standard method.

## Optional strengthening (not required)

- **Source IV directly** from NSE's revised option chain (now shows IV per strike).
- **Source real Greeks** from a broker API (Zerodha/Upstox/Fyers publish Δ,Γ,Θ,ν,IV).
- **Validate** recovered ATM IV against **India VIX**.
- **Forward-based IV:** use the put-call-parity implied forward instead of spot.

## Files / evidence

| Artifact | Location |
|---|---|
| Greeks function | `src/utils.py::black_scholes_greeks`; notebook cell 10 (`bs_greeks`) |
| IV inversion | notebook cell 10 (`implied_volatility`) |
| Validation test | [`../tests/test_greeks.py`](../tests/test_greeks.py) |

## Verification

`.venv/Scripts/python objective_approch/objective1/tests/test_greeks.py` → **ALL GREEK CHECKS PASSED**.
