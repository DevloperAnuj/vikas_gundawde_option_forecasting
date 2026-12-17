"""
fetch_bhavcopy.py – Build a REAL historical NIFTY options dataset from NSE F&O bhavcopy.

The live NSE option chain only ever returns *today*; for a real time series we use
NSE's daily derivatives bhavcopy archives, which carry real EOD option prices,
open interest, expiries and underlying value for every strike.

Two on-disk formats are supported transparently:
  * new (2024 -> today) : content/fo/BhavCopy_NSE_FO_0_0_0_<YYYYMMDD>_F_0000.csv.zip
  * old (<= 2023)       : content/historical/DERIVATIVES/<Y>/<MON>/fo<DD><MON><Y>bhav.csv.zip

The old format has no underlying price, so it is filled from the yfinance OHLCV
cache (data/nifty_hist_2y.csv) when available.

Output (default): data/nifty_options_real.parquet   (+ a small CSV sample)

Run:
    .venv/Scripts/python data/fetch_bhavcopy.py                       # last 2 years
    .venv/Scripts/python data/fetch_bhavcopy.py --max-days 5          # smoke test
    .venv/Scripts/python data/fetch_bhavcopy.py --start 2024-12-01 --end 2026-12-17
"""

from __future__ import annotations

import argparse
import io
import json
import time
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parent
OHLCV_CACHE = DATA_DIR / "nifty_hist_2y.csv"
OUT_PARQUET = DATA_DIR / "nifty_options_real.parquet"
OUT_SAMPLE = DATA_DIR / "nifty_options_real_sample.csv"
PROGRESS = DATA_DIR / "nifty_options_real_progress.json"

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"),
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
}

NEW_URL = ("https://nsearchives.nseindia.com/content/fo/"
           "BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip")
OLD_URL = ("https://nsearchives.nseindia.com/content/historical/DERIVATIVES/"
           "{y}/{mon}/fo{dd}{mon}{y}bhav.csv.zip")

# Columns we keep from the raw bhavcopy.
KEEP = ["date", "expiry", "strike", "optionType", "lastPrice",
        "openInterest", "underlying_close"]


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #
def _download(url: str, retries: int = 3, timeout: int = 30):
    """Return file bytes, or None for 404 / permanent failure."""
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            if r.status_code == 200 and len(r.content) > 1000:
                return r.content
            if r.status_code == 404:
                return None
            time.sleep(1.5 * (attempt + 1))
        except requests.RequestException:
            time.sleep(1.5 * (attempt + 1))
    return None


def _read_zip_csv(content: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        return pd.read_csv(z.open(z.namelist()[0]), low_memory=False)


# --------------------------------------------------------------------------- #
# Parsing helpers
# --------------------------------------------------------------------------- #
def _to_date(s) -> pd.Series:
    return pd.to_datetime(s, errors="coerce")


def _parse_day_frame(day: date, frame: pd.DataFrame) -> pd.DataFrame | None:
    """Map a new-format bhavcopy frame to our schema (NIFTY index options only)."""
    df = frame[frame["TckrSymb"].astype(str).str.strip() == "NIFTY"].copy()
    df = df[df["FinInstrmTp"].astype(str).str.strip() == "IDO"]  # index options
    if df.empty:
        return None
    out = pd.DataFrame({
        "date": _to_date(df["TradDt"]),
        "expiry": _to_date(df["XpryDt"]),
        "strike": pd.to_numeric(df["StrkPric"], errors="coerce"),
        "optionType": df["OptnTp"].astype(str).str.strip(),
        "lastPrice": pd.to_numeric(df["ClsPric"], errors="coerce"),
        "openInterest": pd.to_numeric(df["OpnIntrst"], errors="coerce"),
        "underlying_close": pd.to_numeric(df["UndrlygPric"], errors="coerce"),
    })
    return out


def _parse_old_frame(day: date, frame: pd.DataFrame,
                     close_lookup: dict) -> pd.DataFrame | None:
    """Map an old-format bhavcopy frame to our schema (NIFTY index options only)."""
    df = frame[(frame["SYMBOL"].astype(str).str.strip() == "NIFTY") &
               (frame["INSTRUMENT"].astype(str).str.strip() == "OPTIDX")].copy()
    if df.empty:
        return None
    last = pd.to_numeric(df["CLOSE"], errors="coerce")
    last = last.where(last > 0, pd.to_numeric(df["SETTLE_PR"], errors="coerce"))
    out = pd.DataFrame({
        "date": pd.Timestamp(day),
        "expiry": _to_date(df["EXPIRY_DT"]),
        "strike": pd.to_numeric(df["STRIKE_PR"], errors="coerce"),
        "optionType": df["OPTION_TYP"].astype(str).str.strip(),
        "lastPrice": last,
        "openInterest": pd.to_numeric(df["OPEN_INT"], errors="coerce"),
        "underlying_close": np.nan,
    })
    out["underlying_close"] = out["underlying_close"].fillna(
        close_lookup.get(pd.Timestamp(day).normalize(), np.nan))
    return out


def _load_close_lookup() -> dict:
    if not OHLCV_CACHE.exists():
        return {}
    o = pd.read_csv(OHLCV_CACHE, parse_dates=["Date"])
    return {d.normalize(): float(c) for d, c in zip(o["Date"], o["Close"])}


# --------------------------------------------------------------------------- #
# Fetch a single day
# --------------------------------------------------------------------------- #
def fetch_day(day: date, close_lookup: dict) -> pd.DataFrame | None:
    content = _download(NEW_URL.format(ymd=day.strftime("%Y%m%d")))
    if content is not None:
        try:
            return _parse_day_frame(day, _read_zip_csv(content))
        except Exception:
            return None
    # fall back to the old per-month archive
    content = _download(OLD_URL.format(y=day.strftime("%Y"), mon=day.strftime("%b").upper(),
                                       dd=day.strftime("%d")))
    if content is not None:
        try:
            return _parse_old_frame(day, _read_zip_csv(content), close_lookup)
        except Exception:
            return None
    return None


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["date", "expiry", "strike", "optionType", "lastPrice"])
    df = df[(df["strike"] > 0) & (df["lastPrice"] > 0.05)]
    df = df[df["expiry"] > df["date"]]
    df = df[df["optionType"].isin(["CE", "PE"])]
    df["openInterest"] = df["openInterest"].fillna(0).astype("int64")
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def run(start: date, end: date, sleep: float = 0.35, max_days: int | None = None):
    close_lookup = _load_close_lookup()
    frames, ok, miss = [], 0, 0
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    days = [d for d in days if d.weekday() < 5]          # skip weekends
    if max_days:
        days = days[:max_days]

    t0 = time.time()
    for n, day in enumerate(days, 1):
        df = fetch_day(day, close_lookup)
        if df is not None and not df.empty:
            frames.append(df)
            ok += 1
        else:
            miss += 1
        if n % 25 == 0 or n == len(days):
            rate = n / max(time.time() - t0, 1e-9)
            print(f"  {n}/{len(days)} days | ok={ok} missing={miss} "
                  f"| {rate:.1f} days/s | rows={sum(len(f) for f in frames):,}")
        time.sleep(sleep)

    if not frames:
        print("No data fetched.")
        return None
    all_df = _clean(pd.concat(frames, ignore_index=True))
    all_df = all_df.drop_duplicates(
        subset=["date", "expiry", "strike", "optionType"], keep="last")
    all_df = all_df.sort_values(["date", "expiry", "strike", "optionType"]).reset_index(drop=True)
    return all_df


def _save(df: pd.DataFrame):
    df.to_parquet(OUT_PARQUET, index=False)
    df.head(5000).to_csv(OUT_SAMPLE, index=False)
    print(f"\nSaved {len(df):,} real option rows -> {OUT_PARQUET.name} "
          f"({OUT_PARQUET.stat().st_size/1e6:.1f} MB)")
    print(f"Sample -> {OUT_SAMPLE.name}")
    print(f"  dates   : {df['date'].min().date()} -> {df['date'].max().date()} "
          f"({df['date'].nunique()} days, {df['expiry'].nunique()} expiries)")
    print(f"  types   : {df['optionType'].value_counts().to_dict()}")
    print(f"  strikes : {df['strike'].min():.0f} - {df['strike'].max():.0f}")


def _self_check():
    """Runnable check: parse a known real bhavcopy day end-to-end."""
    day = date(2024, 1, 15)
    df = fetch_day(day, _load_close_lookup())
    assert df is not None and len(df) > 100, f"no rows for {day}"
    df = _clean(df)
    assert set(df["optionType"].unique()) <= {"CE", "PE"}
    assert (df["strike"] > 0).all() and (df["lastPrice"] > 0).all()
    assert (df["expiry"] > df["date"]).all()
    assert df["underlying_close"].notna().all()
    print(f"[self-check] OK: {len(df)} real NIFTY option rows on {day}, "
          f"CE={(df.optionType=='CE').sum()} PE={(df.optionType=='PE').sum()}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch real NIFTY option history from NSE bhavcopy.")
    ap.add_argument("--start", default=(date.today() - timedelta(days=730)).isoformat())
    ap.add_argument("--end", default=date.today().isoformat())
    ap.add_argument("--sleep", type=float, default=0.35, help="seconds between requests")
    ap.add_argument("--max-days", type=int, default=None, help="limit trading days (smoke test)")
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args()

    if args.self_check:
        return _self_check()

    start = datetime.strptime(args.start, "%Y-%m-%d").date()
    end = datetime.strptime(args.end, "%Y-%m-%d").date()
    print(f"Fetching real NIFTY option data {start} -> {end} (sleep {args.sleep}s)")
    df = run(start, end, sleep=args.sleep, max_days=args.max_days)
    if df is not None and len(df):
        _save(df)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
