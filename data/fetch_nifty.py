"""
fetch_nifty.py – One-off script to download 6 months of Nifty50 OHLCV data.

Run from the project root:
    python data/fetch_nifty.py

Output: data/nifty_hist.csv
"""

from pathlib import Path
from datetime import datetime, timedelta
import sys

OUTPUT_PATH = Path(__file__).resolve().parent / "nifty_hist.csv"


def fetch_via_yfinance() -> bool:
    try:
        import yfinance as yf

        end = datetime.today()
        start = end - timedelta(days=190)  # ~6 months + buffer
        ticker = yf.Ticker("^NSEI")
        df = ticker.history(start=start.strftime("%Y-%m-%d"),
                            end=end.strftime("%Y-%m-%d"),
                            interval="1d")

        if df.empty:
            return False

        df = df.reset_index()[["Date", "Open", "High", "Low", "Close", "Volume"]]
        df["Date"] = df["Date"].dt.tz_localize(None).dt.normalize()
        df = df.sort_values("Date").reset_index(drop=True)
        df.to_csv(OUTPUT_PATH, index=False)
        print(f"[yfinance] Saved {len(df)} rows → {OUTPUT_PATH}")
        return True
    except Exception as exc:
        print(f"[yfinance] Failed: {exc}")
        return False


def fetch_via_nsepy() -> bool:
    try:
        from nsepy import get_history
        from nsepy.symbols import get_index_pe_history
        from datetime import date

        end = date.today()
        start = end - timedelta(days=190)
        df = get_history(symbol="NIFTY 50", start=start, end=end, index=True)

        if df.empty:
            return False

        df = df.reset_index()
        df = df.rename(columns={"Date": "Date", "Open": "Open", "High": "High",
                                 "Low": "Low", "Close": "Close", "Volume": "Volume"})
        df = df[["Date", "Open", "High", "Low", "Close", "Volume"]]
        df.to_csv(OUTPUT_PATH, index=False)
        print(f"[nsepy] Saved {len(df)} rows → {OUTPUT_PATH}")
        return True
    except Exception as exc:
        print(f"[nsepy] Failed: {exc}")
        return False


if __name__ == "__main__":
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    if fetch_via_yfinance():
        sys.exit(0)

    print("yfinance unavailable – trying nsepy fallback…")
    if fetch_via_nsepy():
        sys.exit(0)

    print(
        "\nBoth sources failed.\n"
        "Please manually download Nifty50 OHLCV data and save it as:\n"
        f"  {OUTPUT_PATH}\n"
        "Required columns: Date, Open, High, Low, Close, Volume"
    )
    sys.exit(1)
