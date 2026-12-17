"""
app.py – Streamlit dashboard for CNN-LSTM Option Premium Forecasting.

Run:
    streamlit run app.py
"""

import sys
from pathlib import Path

import streamlit as st

# Allow imports from src/
sys.path.insert(0, str(Path(__file__).parent))

# ---------------------------------------------------------------------------
# Page config (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Option Premium Forecaster",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .metric-box {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #7b61ff44;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
    }
    .big-premium {
        font-size: 3.2rem;
        font-weight: 700;
        color: #7b61ff;
        letter-spacing: 1px;
    }
    .premium-label {
        font-size: 0.9rem;
        color: #aaa;
        margin-bottom: 0.3rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Title
# ---------------------------------------------------------------------------
st.title("📈 Option Premium Forecaster")
st.caption("Deep Learning (CNN-LSTM) powered option pricing for Nifty50")

# ---------------------------------------------------------------------------
# Sidebar – User Inputs
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Market Inputs")

    option_type = st.selectbox("Option Type", ["Call (CE)", "Put (PE)"])
    otype_code = "c" if option_type.startswith("Call") else "p"

    S = st.number_input(
        "Underlying Price (S) ₹",
        min_value=1.0, max_value=100_000.0,
        value=22_500.0, step=50.0,
        help="Current Nifty50 index level",
    )
    K = st.number_input(
        "Strike Price (K) ₹",
        min_value=1.0, max_value=100_000.0,
        value=22_500.0, step=50.0,
    )
    tte_days = st.slider(
        "Time to Expiry (days)", min_value=1, max_value=365,
        value=7, step=1,
    )
    sigma = st.slider(
        "Implied Volatility (%)", min_value=1.0, max_value=100.0,
        value=15.0, step=0.5,
    ) / 100.0
    r = st.slider(
        "Risk-Free Rate (%)", min_value=0.0, max_value=15.0,
        value=6.5, step=0.1,
    ) / 100.0
    oi = st.number_input(
        "Open Interest (contracts)", min_value=0,
        value=50_000, step=1000,
    )

    iv_mode = st.radio(
        "Implied Volatility mode",
        ["Manual (use the slider)", "Auto-forecast (deep model)"],
        help="Auto-forecast uses the objective-2 per-strike model to predict "
             "tomorrow's change in IV, then feeds the updated IV to the CNN-LSTM.",
    )

    st.divider()
    auto_greeks = st.checkbox("Auto-compute Greeks from B-S", value=True)
    if not auto_greeks:
        st.subheader("Manual Greeks")
        manual_delta = st.number_input("Delta", value=0.5, step=0.01, format="%.4f")
        manual_gamma = st.number_input("Gamma", value=0.002, step=0.0001, format="%.5f")
        manual_theta = st.number_input("Theta (daily)", value=-10.0, step=0.1, format="%.4f")
        manual_vega = st.number_input("Vega (per 1% IV)", value=5.0, step=0.1, format="%.4f")

    st.divider()
    with st.expander("Model Performance (test set)", expanded=True):
        import json as _json
        from pathlib import Path as _Path
        _mdir = _Path(__file__).resolve().parent / "model"

        _tm_file = _mdir / "test_metrics.json"
        if _tm_file.exists():
            _tm = _json.loads(_tm_file.read_text())
            st.caption("CNN-LSTM vs Linear Regression — per moneyness regime (objective d)")
            _tbl = "| Regime | CNN R² | LR R² | CNN MSE | LR MSE | MAE | MAPE |\n"
            _tbl += "|---|---|---|---|---|---|---|\n"
            for _r, _m in _tm.items():
                _tbl += (f"| {_r} | {_m['r2']:.3f} | {_m['r2_lr']:.3f} | "
                         f"{_m['mse']:,.0f} | {_m['mse_lr']:,.0f} | "
                         f"{_m['mae']:.1f} | {_m['mape']:.1f}% |\n")
            st.markdown(_tbl)
        else:
            st.caption("test_metrics.json not found in model/.")

        _gm_file = _mdir / "garch_metrics.json"
        _pm_file = _mdir / "iv_perstrike_metrics.json"
        if _gm_file.exists() and _pm_file.exists():
            _gm = _json.loads(_gm_file.read_text())
            _pm = _json.loads(_pm_file.read_text())
            st.caption("Volatility models (objective b) — per-strike IV change vs baselines")
            st.markdown(
                "| Model | R² | RMSE |\n|---|---|---|\n"
                f"| Random walk | {_pm['test']['rw']['r2']:.3f} | {_pm['test']['rw']['rmse']:.2f} |\n"
                f"| Ridge | {_pm['test']['ridge']['r2']:.3f} | {_pm['test']['ridge']['rmse']:.2f} |\n"
                f"| **Deep MLP** | **{_pm['test']['mlp']['r2']:.3f}** | **{_pm['test']['mlp']['rmse']:.2f}** |\n"
            )
            st.caption(
                f"Daily ATM IV change: GARCH MAE {_gm['iv_change']['garch_raw']['mae']:.2f} pp "
                f"vs random-walk {_gm['iv_change']['rw']['mae']:.2f} pp."
            )

        st.caption(
            "**Features used:** Delta, Gamma, Theta, Vega, "
            "Time-to-Expiry (years), Implied Volatility, "
            "Open Interest, Underlying Close Price"
        )

# ---------------------------------------------------------------------------
# Compute Greeks
# ---------------------------------------------------------------------------
from src.utils import black_scholes_greeks, normalize_input  # noqa: E402

T = tte_days / 365.0

# Objective (b) — Mode B: forecast tomorrow's IV with the per-strike deep model
# and use the updated IV for the Greeks and the premium CNN-LSTM.
iv_change_pred: float | None = None
if iv_mode.startswith("Auto"):
    try:
        from src.iv_forecast import predict_iv_change  # noqa: E402
        iv_change_pred = predict_iv_change(
            iv=sigma * 100, mon=(K - S) / S, days=tte_days,
            is_call=(otype_code == "c"),
        )
        sigma = max(sigma + iv_change_pred / 100.0, 0.005)  # downstream uses forecast IV
    except Exception as exc:  # noqa: BLE001
        st.sidebar.warning(f"IV forecast unavailable: {exc}")

if auto_greeks:
    greeks = black_scholes_greeks(S, K, T, r, sigma, otype_code)
    delta = greeks["delta"]
    gamma = greeks["gamma"]
    theta = greeks["theta"]
    vega  = greeks["vega"]
else:
    delta, gamma, theta, vega = manual_delta, manual_gamma, manual_theta, manual_vega

# ---------------------------------------------------------------------------
# Greeks display row
# ---------------------------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Delta (Δ)", f"{delta:.4f}")
col2.metric("Gamma (Γ)", f"{gamma:.5f}")
col3.metric("Theta (Θ) /day", f"{theta:.4f}")
col4.metric("Vega (ν) /1% IV", f"{vega:.4f}")

if iv_change_pred is not None:
    st.info(
        f"**Objective-2 IV forecast (Mode B):** predicted next-day change "
        f"**{iv_change_pred:+.2f} pp** → IV **{sigma * 100:.2f}%** "
        f"is fed to the CNN-LSTM (and the Greeks above)."
    )

st.divider()

# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
feature_dict = {
    "delta":               delta,
    "gamma":               gamma,
    "theta":               theta,
    "vega":                vega,
    "time_to_expiry_years": T,
    "impliedVolatility":   sigma * 100,  # model trained on IV as percentage (e.g. 15.0 not 0.15)
    "openInterest":        float(oi),
    "underlying_close":    S,
}

predicted_premium: float | None = None
predicted_time_value: float | None = None
error_msg: str | None = None

# Objective (a): the model approximates TIME VALUE from Greeks.
# Legacy models predict premium directly, so adapt on the fly.
intrinsic_now = max(S - K, 0.0) if otype_code == "c" else max(K - S, 0.0)

try:
    from src.predictor import atm_band, model_target, predict_premium  # noqa: E402

    # Moneyness regime (ATM band must match training; read from model_meta.json).
    _band = atm_band()
    if abs(S - K) <= _band * S:
        _mreg = "ATM"
    elif intrinsic_now > 0:
        _mreg = "ITM"
    else:
        _mreg = "OTM"
    regime_key = ("CE" if otype_code == "c" else "PE") + "_" + _mreg

    normalized = normalize_input(feature_dict, regime_key)
    raw = predict_premium(normalized, regime_key)
    if model_target() == "time_value":
        predicted_time_value = max(raw, 0.0)
        predicted_premium = predicted_time_value + intrinsic_now
    else:
        predicted_premium = raw
        predicted_time_value = max(raw - intrinsic_now, 0.0)
except FileNotFoundError as exc:
    error_msg = str(exc)
except Exception as exc:
    error_msg = f"Prediction error: {exc}"

# ---------------------------------------------------------------------------
# Premium display
# ---------------------------------------------------------------------------
left_col, right_col = st.columns([1, 2])

with left_col:
    if predicted_premium is not None:
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="premium-label">CNN-LSTM Predicted Premium</div>
                <div class="big-premium">₹{predicted_premium:,.2f}</div>
                <div style="color:#aaa; font-size:0.8rem; margin-top:0.4rem;">
                    {option_type} · Strike {K:,.0f} · {tte_days}d expiry · <b>{regime_key}</b> model
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Black-Scholes reference price
        from scipy.stats import norm  # noqa: E402
        import numpy as np  # noqa: E402
        if T > 0 and sigma > 0:
            d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
            d2 = d1 - sigma * np.sqrt(T)
            if otype_code == "c":
                bs_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
            else:
                bs_price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
            delta_pct = ((predicted_premium - bs_price) / bs_price * 100) if bs_price else 0
            st.metric(
                "Black-Scholes Reference",
                f"₹{bs_price:,.2f}",
                delta=f"{delta_pct:+.1f}% vs B-S",
                delta_color="normal",
            )

        # Held-out test accuracy for the active regime (objective d reporting)
        try:
            import json as _j
            from pathlib import Path as _P
            _m = _j.loads(
                (_P(__file__).resolve().parent / "model" / "test_metrics.json").read_text()
            ).get(regime_key)
            if _m:
                st.caption(
                    f"**{regime_key}** held-out test: MAE ₹{_m['mae']:.1f} · "
                    f"MAPE {_m['mape']:.1f}% · R² {_m['r2']:.3f} "
                    f"(Linear Regression R² {_m['r2_lr']:.3f})."
                )
        except Exception:
            pass
    else:
        st.warning(
            "**Model not loaded.** Place the six `option_model_<REGIME>.keras`, "
            "`scalers.pkl`, `feature_columns.pkl`, and `model_meta.json` in the "
            "`model/` directory.\n\n"
            f"Details: {error_msg}"
        )
        # Still show Black-Scholes as fallback
        import numpy as np  # noqa: E402
        from scipy.stats import norm  # noqa: E402
        if T > 0 and sigma > 0:
            d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
            d2 = d1 - sigma * np.sqrt(T)
            if otype_code == "c":
                bs_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
            else:
                bs_price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
            st.metric("Black-Scholes Price (fallback)", f"₹{bs_price:,.2f}")

# ---------------------------------------------------------------------------
# Candlestick chart
# ---------------------------------------------------------------------------
with right_col:
    st.subheader("Nifty50 Price Chart")
    try:
        from src.chart import get_candlestick_figure  # noqa: E402
        fig = get_candlestick_figure(
            predicted_premium=predicted_premium,
            strike_price=K,
            days=90,
        )
        st.plotly_chart(fig, width='stretch')
    except FileNotFoundError:
        st.info(
            "**Nifty50 price data not found.**  "
            "Run `python data/fetch_nifty.py` to download it, "
            "then refresh this page."
        )
    except Exception as exc:
        st.error(f"Chart error: {exc}")

# ---------------------------------------------------------------------------
# Option chain payoff diagram
# ---------------------------------------------------------------------------
st.subheader("Premium vs Strike (holding everything else constant)")
try:
    import numpy as np  # noqa: E402
    import plotly.graph_objects as go  # noqa: E402
    from scipy.stats import norm  # noqa: E402

    strikes = np.linspace(S * 0.85, S * 1.15, 60)
    bs_premiums, dl_premiums = [], []

    for strike in strikes:
        _d1 = (np.log(S / strike) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T)) if T > 0 and sigma > 0 else 0
        _d2 = _d1 - sigma * np.sqrt(T) if T > 0 else 0
        if otype_code == "c":
            bs = S * norm.cdf(_d1) - strike * np.exp(-r * T) * norm.cdf(_d2)
        else:
            bs = strike * np.exp(-r * T) * norm.cdf(-_d2) - S * norm.cdf(-_d1)
        bs_premiums.append(max(bs, 0))

    payoff_fig = go.Figure()
    payoff_fig.add_trace(go.Scatter(
        x=strikes, y=bs_premiums,
        mode="lines", name="Black-Scholes",
        line=dict(color="#ffa726", width=2, dash="dash"),
    ))

    if predicted_premium is not None:
        payoff_fig.add_trace(go.Scatter(
            x=[K], y=[predicted_premium],
            mode="markers", name="CNN-LSTM Prediction",
            marker=dict(color="#7b61ff", size=12, symbol="diamond"),
        ))

    payoff_fig.add_vline(
        x=S, line_dash="dot", line_color="#26a69a",
        annotation_text="Spot", annotation_position="top right",
    )
    payoff_fig.update_layout(
        template="plotly_dark",
        height=300,
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        xaxis_title="Strike Price (₹)",
        yaxis_title="Premium (₹)",
        margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"),
    )
    st.plotly_chart(payoff_fig, width='stretch')
except Exception as exc:
    st.warning(f"Payoff diagram error: {exc}")

# ---------------------------------------------------------------------------
# Reasoning Panel
# ---------------------------------------------------------------------------
st.divider()
st.subheader("Why this price? – Model Reasoning")

import numpy as np          # noqa: E402 (already imported above, safe to repeat)
from scipy.stats import norm  # noqa: E402

# ---- Re-compute B-S price at module scope so reasoning can use it ----
bs_price = None
if T > 0 and sigma > 0 and S > 0 and K > 0:
    _d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    _d2 = _d1 - sigma * np.sqrt(T)
    if otype_code == "c":
        bs_price = float(S * norm.cdf(_d1) - K * np.exp(-r * T) * norm.cdf(_d2))
    else:
        bs_price = float(K * np.exp(-r * T) * norm.cdf(-_d2) - S * norm.cdf(-_d1))
    bs_price = max(bs_price, 0.0)

# ── helper ──────────────────────────────────────────────────────────────────
def _bar(value: float, low: float, high: float, color: str = "#7b61ff") -> str:
    pct = min(max((value - low) / max(high - low, 1e-9), 0), 1) * 100
    return (
        f'<div style="background:#1e1e2e;border-radius:4px;height:8px;margin-top:4px">'
        f'<div style="width:{pct:.1f}%;background:{color};height:8px;border-radius:4px"></div>'
        f'</div>'
    )

# ── Column layout ────────────────────────────────────────────────────────────
r1c1, r1c2, r1c3 = st.columns(3)

# ─── Column 1: Moneyness & value breakdown ──────────────────────────────────
with r1c1:
    st.markdown("#### Moneyness & Value")

    moneyness_pts  = S - K if otype_code == "c" else K - S
    intrinsic      = max(moneyness_pts, 0.0)
    time_val       = (predicted_time_value if predicted_time_value is not None
                      else max((predicted_premium or bs_price or 0) - intrinsic, 0.0))

    if moneyness_pts > 50:
        mono_label, mono_color = "In-The-Money (ITM)", "#26a69a"
        mono_note = f"Option has ₹{intrinsic:,.2f} intrinsic value — it would be profitable to exercise right now."
    elif moneyness_pts < -50:
        mono_label, mono_color = "Out-of-The-Money (OTM)", "#ef5350"
        mono_note = "Option has zero intrinsic value — premium is purely time value and volatility expectation."
    else:
        mono_label, mono_color = "At-The-Money (ATM)", "#ffa726"
        mono_note = "Strike ≈ Spot. Highest time value, most sensitive to vol (Gamma/Vega peak here)."

    st.markdown(
        f'<span style="color:{mono_color};font-weight:700">{mono_label}</span><br>'
        f'<span style="color:#aaa;font-size:0.83rem">{mono_note}</span>',
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    prem_for_breakdown = predicted_premium or bs_price or 1
    iv_pct = intrinsic / prem_for_breakdown * 100
    tv_pct = time_val  / prem_for_breakdown * 100

    st.markdown(f"**Intrinsic value:** ₹{intrinsic:,.2f} ({iv_pct:.0f}%)")
    st.markdown(
        _bar(intrinsic, 0, prem_for_breakdown, "#26a69a"),
        unsafe_allow_html=True,
    )
    st.markdown(f"**Time value:** ₹{time_val:,.2f} ({tv_pct:.0f}%)")
    st.markdown(
        _bar(time_val, 0, prem_for_breakdown, "#7b61ff"),
        unsafe_allow_html=True,
    )
    st.caption(
        "Intrinsic = how much the option is worth *right now* if exercised. "
        "Time value = extra premium buyers pay for future uncertainty."
    )

# ─── Column 2: Greeks interpretation ────────────────────────────────────────
with r1c2:
    st.markdown("#### Greeks Contribution")

    nifty_move_1pct = S * 0.01

    st.markdown(
        f"**Delta Δ = {delta:.4f}**  \n"
        f"A 1% move in Nifty (≈ ₹{nifty_move_1pct:,.0f}) "
        f"{'adds' if delta > 0 else 'removes'} ~₹{abs(delta * nifty_move_1pct):,.2f} to this option."
    )
    st.markdown(
        _bar(abs(delta), 0, 1, "#ffa726"),
        unsafe_allow_html=True,
    )

    st.markdown(
        f"**Gamma Γ = {gamma:.5f}**  \n"
        f"Delta itself changes by {gamma:.5f} for every ₹1 move. "
        f"{'High Gamma – large accelerating moves in either direction.' if gamma > 0.003 else 'Low Gamma – delta is relatively stable.'}"
    )

    st.markdown(
        f"**Theta Θ = ₹{theta:,.4f}/day**  \n"
        f"This option *loses* ₹{abs(theta):,.2f} per calendar day from time decay alone. "
        f"Over {tte_days}d that is ₹{abs(theta) * tte_days:,.2f} total time erosion."
    )
    st.markdown(
        _bar(abs(theta), 0, max(abs(theta) * 3, 1), "#ef5350"),
        unsafe_allow_html=True,
    )

    st.markdown(
        f"**Vega ν = ₹{vega:,.4f} per 1% IV**  \n"
        f"A 1% rise in implied volatility adds ₹{vega:,.2f} to the premium. "
        f"At current IV of {sigma*100:.1f}%, "
        f"{'vol is elevated — premium inflated.' if sigma > 0.20 else 'vol is moderate — fair pricing.'}"
    )
    st.markdown(
        _bar(vega, 0, max(vega * 3, 1), "#26a69a"),
        unsafe_allow_html=True,
    )

# ─── Column 3: Market signals & model gap ───────────────────────────────────
with r1c3:
    st.markdown("#### Market Signals")

    # IV level
    iv_pct_val = sigma * 100
    if iv_pct_val < 12:
        iv_regime, iv_color = "Low volatility regime", "#26a69a"
        iv_note = "Market is calm. Options are cheap. Sellers have edge."
    elif iv_pct_val < 20:
        iv_regime, iv_color = "Normal volatility regime", "#ffa726"
        iv_note = "Typical market conditions. Fair pricing expected."
    else:
        iv_regime, iv_color = "High volatility regime", "#ef5350"
        iv_note = "Market is fearful / event-driven. Premiums are inflated."

    st.markdown(
        f'**IV: {iv_pct_val:.1f}%** — '
        f'<span style="color:{iv_color}">{iv_regime}</span><br>'
        f'<span style="color:#aaa;font-size:0.82rem">{iv_note}</span>',
        unsafe_allow_html=True,
    )
    st.markdown(
        _bar(iv_pct_val, 5, 50, iv_color),
        unsafe_allow_html=True,
    )

    # Open Interest signal
    oi_note = (
        "Very high OI — strong directional conviction or heavy hedging at this strike."
        if oi > 100_000 else
        "Moderate OI — average market participation."
        if oi > 30_000 else
        "Low OI — limited market interest at this strike."
    )
    st.markdown(f"**Open Interest: {oi:,}**  \n{oi_note}")

    # CNN-LSTM vs B-S gap
    if bs_price and bs_price > 0 and predicted_premium:
        gap       = predicted_premium - bs_price
        gap_pct   = gap / bs_price * 100
        gap_color = "#26a69a" if gap >= 0 else "#ef5350"
        gap_word  = "above" if gap >= 0 else "below"
        reasons = []
        if abs(gap_pct) < 2:
            reasons.append("Model closely agrees with B-S — market conditions are typical.")
        else:
            if sigma > 0.20:
                reasons.append("High IV is skewing the premium beyond B-S assumptions.")
            if abs(moneyness_pts) < 100:
                reasons.append("ATM options have highest model complexity — non-linear effects dominate.")
            if oi > 80_000:
                reasons.append("High open interest signals supply/demand pressure not captured by B-S.")
            if tte_days <= 7:
                reasons.append("Near-expiry options show accelerated Gamma/Theta that B-S underestimates.")
            if not reasons:
                reasons.append("Hidden market microstructure patterns detected by the CNN-LSTM.")

        st.markdown(
            f"**CNN-LSTM vs Black-Scholes:**  \n"
            f'<span style="color:{gap_color}">₹{abs(gap):,.2f} ({abs(gap_pct):.1f}%) {gap_word} B-S</span><br>'
            f'<span style="color:#aaa;font-size:0.82rem">{" ".join(reasons)}</span>',
            unsafe_allow_html=True,
        )

# ─── Full feature input table ────────────────────────────────────────────────
st.markdown("#### All Input Features Sent to the Model")
import pandas as pd  # noqa: E402

feature_table = pd.DataFrame([
    {"Feature":                "Underlying Price (S)",     "Value": f"₹{S:,.2f}",          "Role": "Base asset price – anchor for all option pricing"},
    {"Feature":                "Strike Price (K)",         "Value": f"₹{K:,.2f}",          "Role": "Determines intrinsic value and moneyness"},
    {"Feature":                "Time to Expiry",           "Value": f"{tte_days}d ({T:.4f}y)", "Role": "Drives time value; premium decays to zero at expiry"},
    {"Feature":                "Implied Volatility",       "Value": f"{sigma*100:.2f}%",    "Role": "Market's forecast of future moves; inflates premium"},
    {"Feature":                "Risk-Free Rate",           "Value": f"{r*100:.2f}%",        "Role": "Opportunity cost; affects present value of strike"},
    {"Feature":                "Open Interest",            "Value": f"{oi:,}",              "Role": "Market participation & liquidity signal at this strike"},
    {"Feature":                "Delta (Δ)",                "Value": f"{delta:.4f}",         "Role": "Probability proxy; directional sensitivity"},
    {"Feature":                "Gamma (Γ)",                "Value": f"{gamma:.5f}",         "Role": "Delta acceleration; highest at ATM near expiry"},
    {"Feature":                "Theta (Θ)",                "Value": f"₹{theta:.4f}/day",    "Role": "Daily time decay cost to option holder"},
    {"Feature":                "Vega (ν)",                 "Value": f"₹{vega:.4f}/1% IV",  "Role": "Sensitivity to volatility changes"},
])
st.dataframe(feature_table, use_container_width=False, hide_index=True, height=390)
