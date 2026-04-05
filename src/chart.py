"""
chart.py – Interactive Plotly candlestick chart for Nifty50 OHLCV data,
with optional predicted-premium annotation overlay.
"""

from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = _ROOT / "data" / "nifty_hist.csv"


def _load_ohlcv() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"nifty_hist.csv not found at {DATA_PATH}. "
            "Run data/fetch_nifty.py first."
        )
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    required = {"Date", "Open", "High", "Low", "Close", "Volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"nifty_hist.csv is missing columns: {missing}")
    return df


def get_candlestick_figure(
    predicted_premium: Optional[float] = None,
    strike_price: Optional[float] = None,
    days: int = 90,
) -> go.Figure:
    """
    Build and return a Plotly figure with:
      - Candlestick chart (last `days` trading days)
      - Volume bars on a secondary y-axis
      - Optional horizontal annotation for predicted premium
      - Optional horizontal line for the strike price

    Parameters
    ----------
    predicted_premium : float or None
        If provided, draws an annotation on the most recent date.
    strike_price      : float or None
        If provided, draws a dashed line for reference.
    days              : int
        Number of most recent trading days to display.
    """
    df = _load_ohlcv()
    df = df.tail(days).copy()

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.75, 0.25],
        vertical_spacing=0.03,
        subplot_titles=("Nifty50 Price", "Volume"),
    )

    # --- Candlestick ---
    fig.add_trace(
        go.Candlestick(
            x=df["Date"],
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Nifty50",
            increasing_line_color="#26a69a",
            decreasing_line_color="#ef5350",
        ),
        row=1, col=1,
    )

    # --- Volume bars ---
    colours = [
        "#26a69a" if c >= o else "#ef5350"
        for c, o in zip(df["Close"], df["Open"])
    ]
    fig.add_trace(
        go.Bar(
            x=df["Date"],
            y=df["Volume"],
            marker_color=colours,
            name="Volume",
            showlegend=False,
        ),
        row=2, col=1,
    )

    # --- Strike price reference line ---
    if strike_price is not None:
        fig.add_hline(
            y=strike_price,
            line_dash="dot",
            line_color="orange",
            annotation_text=f"Strike  {strike_price:,.0f}",
            annotation_position="top left",
            row=1, col=1,
        )

    # --- Predicted premium annotation ---
    if predicted_premium is not None:
        latest_date = df["Date"].iloc[-1]
        latest_close = df["Close"].iloc[-1]
        fig.add_annotation(
            x=latest_date,
            y=latest_close,
            text=f"Predicted Premium: ₹{predicted_premium:,.2f}",
            showarrow=True,
            arrowhead=2,
            arrowcolor="#7b61ff",
            font=dict(color="#7b61ff", size=13, family="monospace"),
            bgcolor="rgba(123,97,255,0.12)",
            bordercolor="#7b61ff",
            borderwidth=1,
            row=1, col=1,
        )
        # Scatter point at latest close
        fig.add_trace(
            go.Scatter(
                x=[latest_date],
                y=[latest_close],
                mode="markers",
                marker=dict(color="#7b61ff", size=10, symbol="diamond"),
                name=f"Predicted ₹{predicted_premium:,.2f}",
            ),
            row=1, col=1,
        )

    fig.update_layout(
        height=560,
        template="plotly_dark",
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
    )
    fig.update_yaxes(title_text="Price (₹)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    fig.update_xaxes(showgrid=False)

    return fig
