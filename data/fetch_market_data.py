"""
fetch_market_data.py – Fetch real NSE/Yahoo market data for training & validation.

Sources
-------
* Nifty50 OHLCV history  : yfinance ("^NSEI")        -> data/nifty_hist_2y.csv
*                                                      data/nifty_hist_5y.csv
*                                                      (5y for the GARCH baseline)
* Nifty option chain     : nsepython (NSE live API)  -> data/nse_option_chain_snapshot.csv

The live NSE chain does NOT expose implied volatility, so it is recovered by
inverting Black-Scholes on the traded last price.

Run from the project root:
    .venv/Scripts/python data/fetch_market_data.py
"""

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
RISK_FREE_RATE = 0.065


def fetch_ohlcv(days: int = 730) -> pd.DataFrame:
    import yfinance as yf

    end = datetime.today()
    start = end - timedelta(days=days)
    raw = yf.download("^NSEI", start=start.strftime("%Y-%m-%d"),
                      end=end.strftime("%Y-%m-%d"), progress=False, auto_adjust=True)
    if raw.empty:
        raise RuntimeError("yfinance returned no OHLCV for ^NSEI")
    raw.columns = [c[0] if isinstance(c, tuple) else c for c in raw.columns]
    df = raw.reset_index()[["Date", "Open", "High", "Low", "Close", "Volume"]]
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None).dt.normalize()
    return df.sort_values("Date").reset_index(drop=True)


def _implied_vol(flag: str, S: float, K: float, T: float, r: float, price: float):
    from py_vollib.black_scholes.implied_volatility import implied_volatility
    try:
        iv = implied_volatility(price, S, K, T, r, flag)
        return iv if np.isfinite(iv) and 0 < iv < 5 else np.nan
    except Exception:
        return np.nan


def fetch_option_chain() -> pd.DataFrame:
    from nsepython import nse_optionchain_scrapper

    chain = nse_optionchain_scrapper("NIFTY")
    today = pd.Timestamp.today().normalize()
    rows = []
    for item in chain["data"]:
        for side in ("CE", "PE"):
            x = item.get(side)
            if not isinstance(x, dict):
                continue
            try:
                strike = float(str(x["strikePrice"]).strip())
            except (KeyError, ValueError):
                continue
            expiry = pd.to_datetime(x.get("expiryDate"), errors="coerce")
            last = float(x.get("lastPrice") or 0)
            S = float(x.get("underlyingValue") or 0)
            if not (strike > 0 and last > 0 and S > 0) or pd.isna(expiry):
                continue
            T = max((expiry - today).days, 0) / 365.0
            iv = _implied_vol("c" if side == "CE" else "p", S, strike, T, RISK_FREE_RATE, last)
            rows.append({
                "date": today,
                "strike": strike,
                "expiry": expiry,
                "optionType": side,
                "lastPrice": last,
                "impliedVolatility": round(iv * 100, 4) if np.isfinite(iv) else np.nan,
                "openInterest": int(x.get("openInterest") or 0),
                "underlying_close": S,
            })
    df = pd.DataFrame(rows).dropna(subset=["impliedVolatility"])
    return df[df["impliedVolatility"] > 0].reset_index(drop=True)


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    try:
        ohlcv = fetch_ohlcv()
        ohlcv.to_csv(DATA_DIR / "nifty_hist_2y.csv", index=False)
        print(f"[yfinance] {len(ohlcv)} OHLCV rows -> data/nifty_hist_2y.csv")
    except Exception as exc:
        print(f"[yfinance] FAILED: {exc}")

    try:
        ohlcv5 = fetch_ohlcv(days=1825)
        ohlcv5.to_csv(DATA_DIR / "nifty_hist_5y.csv", index=False)
        print(f"[yfinance] {len(ohlcv5)} OHLCV rows -> data/nifty_hist_5y.csv")
    except Exception as exc:
        print(f"[yfinance] FAILED: {exc}")

    try:
        chain = fetch_option_chain()
        chain.to_csv(DATA_DIR / "nse_option_chain_snapshot.csv", index=False)
        print(f"[NSE] {len(chain)} option rows "
              f"(CE {(chain.optionType=='CE').sum()}, PE {(chain.optionType=='PE').sum()}) "
              f"-> data/nse_option_chain_snapshot.csv")
    except Exception as exc:
        print(f"[NSE] FAILED: {type(exc).__name__}: {exc}")
