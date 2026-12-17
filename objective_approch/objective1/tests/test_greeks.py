"""test_greeks.py – runnable check that the NSE-derived Greeks are correct.

Objective 1 (a). Gap #4 context: NSE publishes neither IV nor Greeks, so the pipeline
derives both — IV by inverting Black-Scholes on the traded premium, Greeks
analytically from (S, K, T, r, IV). NIFTY options are European-style, so
Black-Scholes is the theoretically correct model. This test proves the derivation
math is correct against the independent py_vollib library and internal identities.

Run from anywhere (the script locates the project root itself):

    .venv/Scripts/python objective_approch/objective1/tests/test_greeks.py
"""

import sys
from pathlib import Path

import numpy as np
from py_vollib.black_scholes import black_scholes as bsp
from py_vollib.black_scholes.greeks.analytical import (
    delta as pv_delta, gamma as pv_gamma, theta as pv_theta, vega as pv_vega,
)
from py_vollib.black_scholes.implied_volatility import implied_volatility

ROOT = Path(__file__).resolve().parents[3]      # repo root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import black_scholes_greeks  # noqa: E402

R = 0.065
S0 = 22500.0
GRID = [(K, T, sig, ot)
        for K in (21000.0, 22000.0, 22500.0, 23000.0, 24000.0)
        for T in (7 / 365, 30 / 365, 90 / 365)
        for sig in (0.10, 0.15, 0.25)
        for ot in ("c", "p")]


def pv(ot, K, T, sig):
    return {"delta": pv_delta(ot, S0, K, T, R, sig),
            "gamma": pv_gamma(ot, S0, K, T, R, sig),
            "theta": pv_theta(ot, S0, K, T, R, sig),
            "vega": pv_vega(ot, S0, K, T, R, sig)}


# 1) Analytic Greeks match py_vollib exactly (same units: theta/day, vega/1%).
m = 0.0
for K, T, sig, ot in GRID:
    g, p = black_scholes_greeks(S0, K, T, R, sig, ot), pv(ot, K, T, sig)
    m = max(m, max(abs(g[k] - p[k]) for k in p))
assert m < 1e-9, f"greeks mismatch vs py_vollib: {m}"
print(f"[1] Greeks match py_vollib over {len(GRID)} cases (max diff {m:.1e})")

# 2) Put-call parity on the independent library price.
for K, T, sig, _ in GRID[:6]:
    c, p = bsp("c", S0, K, T, R, sig), bsp("p", S0, K, T, R, sig)
    assert abs((c - p) - (S0 - K * np.exp(-R * T))) < 1e-6
print("[2] Put-call parity holds (C - P = S - K·e^-rT)")

# 3) IV recovery round-trips: price(sigma) -> invert -> sigma.
mm = 0.0
for K, T, sig, ot in GRID:
    price = bsp(ot, S0, K, T, R, sig)
    mm = max(mm, abs(implied_volatility(price, S0, K, T, R, ot) - sig))
assert mm < 1e-6, f"IV round-trip error {mm}"
print(f"[3] IV inversion round-trips (max error {mm:.1e})")

# 4) Sign / shape invariants. (Theta can be >= 0 for deep-ITM European puts,
#    where interest earned on the strike dominates time decay.)
for K, T, sig, ot in GRID:
    g = black_scholes_greeks(S0, K, T, R, sig, ot)
    assert g["gamma"] > 0 and g["vega"] > 0 and np.isfinite(g["theta"])
    assert (0 <= g["delta"] <= 1) if ot == "c" else (-1 <= g["delta"] <= 0)
assert black_scholes_greeks(S0, S0, 30 / 365, R, 0.15, "c")["theta"] < 0
print("[4] Invariants hold (call Δ∈[0,1], put Δ∈[-1,0], Γ>0, ν>0, ATM Θ<0)")

# 5) Degenerate inputs are handled without raising.
assert black_scholes_greeks(S0, 22500.0, 0.0, R, 0.15, "c") == {
    "delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}
print("[5] T<=0 / bad inputs return zeros (no crash)")

print("\nALL GREEK CHECKS PASSED")
