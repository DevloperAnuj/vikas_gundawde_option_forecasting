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

## Workflow (how the derivation runs)

1. **Collect the knowns.** From each bhavcopy row: `S = underlying_close`,
   `K = strike`, `expiry` date, `lastPrice`. Time to expiry
   `T = (expiry − trade date).days / 365`; rate `r = 0.065`.
2. **Recover IV (backwards).** σ is the only unknown in the pricing formula, so we
   solve for the σ that makes `BS(sigma) = lastPrice` — a numerical root search via
   `py_vollib.black_scholes.implied_volatility.implied_volatility(price,S,K,T,r,flag)`
   (`flag = 'c'` for CE, `'p'` for PE). Keep only finite `0 < IV < 5`; else the row is dropped.
3. **Compute Greeks (forwards).** With σ known, evaluate the standard analytic
   Black-Scholes expressions (below) — `d1, d2` first, then Δ, Γ, Θ, ν.
4. **Build the target.** `intrinsic = max(S−K,0)` (CE) / `max(K−S,0)` (PE);
   `time_value = max(lastPrice − intrinsic, 0)`.

**Feature vector:** the 4 Greeks + `T`, IV, OI, S → target `time_value`.
(The same `black_scholes_greeks` runs at inference time in the app, so training
and serving share one definition — assumption 5.)

## Math & symbols

**Symbols**

| Symbol | Stands for |
|---|---|
| `S` | spot / underlying price (NIFTY close) |
| `K` | strike price |
| `T` | time to expiry, in years |
| `r` | risk-free rate (annual), here `0.065` |
| `σ` (sigma) | volatility — annualised, in decimal (IV/100) |
| `e` | Euler's number, base of natural log |
| `ln` | natural logarithm |
| `√` | square root |
| `Φ(x)` | standard normal **C**umulative **D**istribution **F**unction (area under the bell curve up to x, 0→1) |
| `φ(x)` | standard normal **P**robability **D**ensity **F**unction (height of the bell curve at x) |
| `C`, `P` | call price, put price |

**Intermediate terms**

```
d1 = [ ln(S/K) + (r + σ²/2)·T ] / (σ·√T)
d2 = d1 − σ·√T
```

**IV inversion (step 2)** — solve for σ such that:

```
C = S·Φ(d1) − K·e^(−rT)·Φ(d2)          (call)
P = K·e^(−rT)·Φ(−d2) − S·Φ(−d1)        (put)
```

**Greeks (step 3)**

| Greek | Call | Put | Reading |
|---|---|---|---|
| Delta `Δ` | `Φ(d1)` | `Φ(d1) − 1` | ₹ change per ₹1 move in S |
| Gamma `Γ` | `φ(d1) / (S·σ·√T)` | same | Δ's rate of change |
| Theta `Θ` | `[ −(S·φ(d1)·σ)/(2√T) − r·K·e^(−rT)·Φ(d2) ] / 365` | `[ −(S·φ(d1)·σ)/(2√T) + r·K·e^(−rT)·Φ(−d2) ] / 365` | ₹ change per calendar day (the `÷365`) |
| Vega `ν` | `S·φ(d1)·√T / 100` | same | ₹ change per **1%** move in σ (the `÷100`) |

**Target**

```
intrinsic  = max(S − K, 0)   for CE   |   max(K − S, 0)   for PE
time_value = max(lastPrice − intrinsic, 0)
```

Implementation: `src/utils.py::black_scholes_greeks`; notebook cell 10 (`bs_greeks`).
Validation of the math: [`../tests/test_greeks.py`](../tests/test_greeks.py).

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
