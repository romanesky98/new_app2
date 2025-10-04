import os
import io
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import List, Dict, Optional

import requests
import pandas as pd
import numpy as np
import yfinance as yf
from pandas_datareader import data as pdr
import plotly.graph_objects as go
import streamlit as st
from dateutil import parser as dtparser

st.set_page_config(page_title="All-in-One Macro & Markets", page_icon="📈", layout="wide")


# -------------------------------
# Utilities & Styling
# -------------------------------
def _today_utc():
    return datetime.now(timezone.utc).date()

def _to_utc_ts(dt):
    if isinstance(dt, (datetime, pd.Timestamp)):
        return int(pd.Timestamp(dt).tz_localize("UTC").timestamp())
    return int(pd.Timestamp(dt).tz_localize("UTC").timestamp())

def _safe_lower(s):
    return str(s or "").strip().lower()

def _normalize(
    df: pd.DataFrame,
    mode: str = "none",
    base_date: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    if mode == "none":
        return df
    if mode == "rebased_100":
        rebased = df.copy()
        if base_date is not None and base_date in rebased.index:
            base = rebased.loc[base_date]
        else:
            base = rebased.iloc[0]
        return (rebased / base) * 100.0
    if mode == "pct_change":
        return df.pct_change() * 100.0
    if mode == "std_score":
        return (df - df.mean()) / df.std()
    return df

def _resample(df: pd.DataFrame, rule: str = "D", how: str = "last") -> pd.DataFrame:
    if rule == "None":
        return df
    agg_map = {"last": "last", "mean": "mean", "sum": "sum", "max": "max", "min": "min"}.get(how, "last")
    return df.resample(rule).agg(agg_map)

def _coalesce_name(name: str, fallback: str) -> str:
    s = (name or "").strip()
    return s if s else fallback

# -------------------------------
# Data Connector Contracts
# -------------------------------
class BaseConnector:
    source_name: str = "base"

    @staticmethod
    def help() -> str:
        return ""

    @staticmethod
    def fields() -> Dict[str, str]:
        """Field name => help text."""
        return {}

    @staticmethod
    def fetch(**kwargs) -> pd.DataFrame:
        """Return a single-column DataFrame with DatetimeIndex."""
        raise NotImplementedError


class YahooFinanceConnector(BaseConnector):
    source_name = "Yahoo Finance"

    @staticmethod
    def help() -> str:
        return "Free daily/weekly/monthly OHLCV & adjusted prices for tickers (stocks, ETFs, FX, indices, some crypto)."

    @staticmethod
    def fields() -> Dict[str, str]:
        return {
            "ticker": "Ticker symbol (e.g., SPY, AAPL, ^GSPC, EURUSD=X, BTC-USD)",
            "price_field": "Which field to use (Adj Close, Close, Open, High, Low).",
        }

    @staticmethod
    @st.cache_data(show_spinner=False)
    def fetch(ticker: str, start: str, end: str, price_field: str = "Adj Close") -> pd.DataFrame:
        if not ticker:
            raise ValueError("Ticker is required.")
        yf_tkr = yf.Ticker(ticker)
        hist = yf_tkr.history(start=start, end=end, auto_adjust=False)
        if hist.empty:
            raise ValueError(f"No data returned for {ticker}.")
        field = price_field if price_field in hist.columns else "Adj Close"
        series = hist[field].rename(ticker)
        return series.to_frame()


class FREDConnector(BaseConnector):
    source_name = "FRED"

    @staticmethod
    def help() -> str:
        return "Macro time series (US & global): CPI (CPIAUCSL), Unemployment (UNRATE), GDP (GDPC1), 10Y yield (DGS10), Fed Funds (FEDFUNDS), etc."

    @staticmethod
    def fields() -> Dict[str, str]:
        return {
            "series_id": "FRED series ID (e.g., CPIAUCSL, UNRATE, GDPC1, DGS10, FEDFUNDS).",
        }

    @staticmethod
    @st.cache_data(show_spinner=False)
    def fetch(series_id: str, start: str, end: str) -> pd.DataFrame:
        if not series_id:
            raise ValueError("FRED series_id is required.")
        df = pdr.DataReader(series_id, "fred", start, end)
        if df.empty:
            raise ValueError(f"No data for FRED series '{series_id}'.")
        return df.rename(columns={series_id: series_id})


class CoinGeckoConnector(BaseConnector):
    source_name = "CoinGecko"

    @staticmethod
    def help() -> str:
        return "Crypto prices via public CoinGecko API (no key). Use coin 'id' (e.g., bitcoin, ethereum, solana)."

    @staticmethod
    def fields() -> Dict[str, str]:
        return {
            "coin_id": "CoinGecko coin id (e.g., bitcoin, ethereum, solana).",
            "vs_currency": "Quote currency (e.g., usd, eur).",
        }

    @staticmethod
    @st.cache_data(show_spinner=False)
    def fetch(coin_id: str, vs_currency: str, start: str, end: str) -> pd.DataFrame:
        if not coin_id:
            raise ValueError("coin_id is required.")
        vs = _safe_lower(vs_currency) or "usd"
        t0 = _to_utc_ts(pd.to_datetime(start))
        t1 = _to_utc_ts(pd.to_datetime(end))
        url = (
            f"https://api.coingecko.com/api/v3/coins/{coin_id}/market_chart/range"
            f"?vs_currency={vs}&from={t0}&to={t1}"
        )
        r = requests.get(url, timeout=30)
        if r.status_code != 200:
            raise ValueError(f"CoinGecko API error ({r.status_code}): {r.text[:200]}")
        data = r.json()
        if "prices" not in data or not data["prices"]:
            raise ValueError("No price data returned by CoinGecko.")
        # Convert ms timestamps to datetime
        df = pd.DataFrame(data["prices"], columns=["ts_ms", f"{coin_id}-{vs}".upper()])
        df["date"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True).dt.tz_convert(None)
        df = df.set_index("date").drop(columns=["ts_ms"]).sort_index()
        return df


class URLConnector(BaseConnector):
    source_name = "CSV/JSON URL"

    @staticmethod
    def help() -> str:
        return "Load a time series from any direct CSV or JSON URL. Provide date and value column names."

    @staticmethod
    def fields() -> Dict[str, str]:
        return {
            "url": "Direct link to CSV or JSON (array of objects).",
            "date_col": "Date column name (parseable to datetime).",
            "value_col": "Value column name.",
            "name": "Series name (optional).",
        }

    @staticmethod
    @st.cache_data(show_spinner=False)
    def fetch(url: str, date_col: str, value_col: str, name: Optional[str] = None) -> pd.DataFrame:
        if not url:
            raise ValueError("URL is required.")
        # Try to infer format
        text = requests.get(url, timeout=30).text
        # Heuristics: JSON starts with { or [
        if text.strip().startswith("{") or text.strip().startswith("["):
            data = pd.read_json(io.StringIO(text))
        else:
            data = pd.read_csv(io.StringIO(text))
        if date_col not in data.columns or value_col not in data.columns:
            raise ValueError(f"Columns not found. Available: {list(data.columns)}")
        df = data[[date_col, value_col]].copy()
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col])
        df = df.set_index(date_col).sort_index()
        label = _coalesce_name(name, value_col)
        return df.rename(columns={value_col: label})


CONNECTORS: Dict[str, BaseConnector] = {
    YahooFinanceConnector.source_name: YahooFinanceConnector,
    FREDConnector.source_name: FREDConnector,
    CoinGeckoConnector.source_name: CoinGeckoConnector,
    URLConnector.source_name: URLConnector,
}


# -------------------------------
# Streamlit – Sidebar Controls
# -------------------------------
st.sidebar.title("📦 Data Sources")
st.sidebar.caption("Add multiple series (markets + macro) and plot them together.")

# Global Date Range
default_start = (pd.Timestamp.today() - pd.DateOffset(years=10)).date()
start_date = st.sidebar.date_input("Start date", value=default_start)
end_date = st.sidebar.date_input("End date", value=_today_utc())
if start_date > end_date:
    st.sidebar.error("Start date must be before end date.")

# Resample & Normalize
st.sidebar.markdown("---")
resample_rule = st.sidebar.selectbox(
    "Resample frequency",
    options=["None", "D", "W", "M", "Q", "A"],
    index=1,
    help="Align series to a common frequency before plotting.",
)
resample_how = st.sidebar.selectbox(
    "Resample aggregation",
    options=["last", "mean", "sum", "max", "min"],
    index=0,
)
normalize_mode = st.sidebar.selectbox(
    "Normalization",
    options=["none", "rebased_100", "pct_change", "std_score"],
    index=0,
    help="Rebased 100 (common index), % change, or z-score.",
)

st.sidebar.markdown("---")
conn_choice = st.sidebar.selectbox("Choose a connector", list(CONNECTORS.keys()))

with st.sidebar.form(key="add_series_form"):
    if conn_choice == YahooFinanceConnector.source_name:
        ticker = st.text_input("Ticker (e.g., SPY, AAPL, ^GSPC, EURUSD=X, BTC-USD)")
        field = st.selectbox("Price field", ["Adj Close", "Close", "Open", "High", "Low"], index=0)
        display_name = st.text_input("Display name (optional)")
    elif conn_choice == FREDConnector.source_name:
        series_id = st.text_input("FRED series id (e.g., CPIAUCSL, UNRATE, GDPC1, DGS10)")
        display_name = st.text_input("Display name (optional)")
    elif conn_choice == CoinGeckoConnector.source_name:
        coin_id = st.text_input("Coin id (e.g., bitcoin, ethereum, solana)")
        vs_currency = st.text_input("Quote currency", value="usd")
        display_name = st.text_input("Display name (optional)")
    elif conn_choice == URLConnector.source_name:
        url = st.text_input("CSV/JSON URL")
        date_col = st.text_input("Date column")
        value_col = st.text_input("Value column")
        display_name = st.text_input("Series name (optional)")

    submitted = st.form_submit_button(label="➕ Add series")

# Initialize session state
if "series_specs" not in st.session_state:
    st.session_state.series_specs: List[Dict] = []

# Process add
if submitted:
    try:
        spec = {"connector": conn_choice, "start": str(start_date), "end": str(end_date)}
        if conn_choice == YahooFinanceConnector.source_name:
            spec.update({
                "ticker": ticker.strip(),
                "price_field": field,
                "name": display_name.strip() or ticker.strip(),
            })
        elif conn_choice == FREDConnector.source_name:
            spec.update({
                "series_id": series_id.strip(),
                "name": display_name.strip() or series_id.strip(),
            })
        elif conn_choice == CoinGeckoConnector.source_name:
            spec.update({
                "coin_id": coin_id.strip(),
                "vs_currency": vs_currency.strip() or "usd",
                "name": display_name.strip() or f"{coin_id.strip()}-{vs_currency.strip()}".upper(),
            })
        elif conn_choice == URLConnector.source_name:
            spec.update({
                "url": url.strip(),
                "date_col": date_col.strip(),
                "value_col": value_col.strip(),
                "name": display_name.strip(),
            })

        # Basic validation of required fields handled below at fetch time
        st.session_state.series_specs.append(spec)
        st.toast(f"Added: {spec.get('name', spec.get('ticker', spec.get('series_id', spec.get('coin_id', 'Series'))))}")
    except Exception as e:
        st.sidebar.error(f"Could not add series: {e}")

# List & manage selections
st.sidebar.markdown("### Current series")
if not st.session_state.series_specs:
    st.sidebar.info("No series yet. Add at least one from the form above.")
else:
    remove_idx = st.sidebar.multiselect(
        "Select to remove",
        options=list(range(len(st.session_state.series_specs))),
        format_func=lambda i: st.session_state.series_specs[i].get("name", f"Series {i+1}"),
    )
    if st.sidebar.button("🗑️ Remove selected"):
        st.session_state.series_specs = [s for i, s in enumerate(st.session_state.series_specs) if i not in remove_idx]
        st.toast("Removed selected series.")


# -------------------------------
# Data Fetch + Harmonization
# -------------------------------
@st.cache_data(show_spinner=True)
def _fetch_series(specs: List[Dict]) -> Dict[str, pd.DataFrame]:
    out = {}
    for spec in specs:
        connector = CONNECTORS[spec["connector"]]
        try:
            if connector is YahooFinanceConnector:
                df = connector.fetch(
                    ticker=spec["ticker"],
                    start=spec["start"],
                    end=spec["end"],
                    price_field=spec["price_field"],
                )
                df.columns = [spec["name"]]
            elif connector is FREDConnector:
                df = connector.fetch(
                    series_id=spec["series_id"],
                    start=spec["start"],
                    end=spec["end"],
                )
                df.columns = [spec["name"]]
            elif connector is CoinGeckoConnector:
                df = connector.fetch(
                    coin_id=spec["coin_id"],
                    vs_currency=spec["vs_currency"],
                    start=spec["start"],
                    end=spec["end"],
                )
                df.columns = [spec["name"]]
            elif connector is URLConnector:
                df = connector.fetch(
                    url=spec["url"],
                    date_col=spec["date_col"],
                    value_col=spec["value_col"],
                    name=spec.get("name"),
                )
                df.columns = [spec.get("name") or df.columns[0]]
            # Ensure DatetimeIndex
            df.index = pd.to_datetime(df.index)
            # Drop duplicate index, keep last
            df = df[~df.index.duplicated(keep="last")]
            out[spec.get("name")] = df
        except Exception as e:
            out[spec.get("name", 'Unknown')] = pd.DataFrame()
            st.warning(f"⚠️ Failed to fetch '{spec.get('name', 'Series')}': {e}")
    return out


# -------------------------------
# Main – Header
# -------------------------------
st.title("📈 Macro & Multi-Asset Workbench")
st.caption(
    "Plot **multiple instruments** from **multiple free sources** on a single chart. "
    "Mix asset classes (equities, FX, crypto) with macro (FRED) and custom URLs."
)

with st.expander("ℹ️ Connectors & Tips", expanded=False):
    st.markdown(
        """
**Connectors**
- **Yahoo Finance** — Prices for stocks, ETFs, FX pairs (e.g., `EURUSD=X`), indices (e.g., `^GSPC`), and some crypto (`BTC-USD`).
- **FRED** — Macro series (e.g., `CPIAUCSL`, `UNRATE`, `GDPC1`, `DGS10`, `FEDFUNDS`).
- **CoinGecko** — Crypto via public API. Use coin *id* (e.g., `bitcoin`, `ethereum`), choose `usd`/`eur` quote.
- **CSV/JSON URL** — Point to a direct file on the web; specify date/value columns.

**Popular FRED IDs**
`CPIAUCSL` (CPI), `CPILFESL` (Core CPI), `PCE` (Nominal PCE), `PCEPILFE` (Core PCE),  
`UNRATE` (Unemployment), `GDPC1` (Real GDP), `DGS10` (10Y Treasury), `FEDFUNDS` (Fed Funds),  
`M2SL` (M2), `T10Y2Y` (2s10s spread), `VIXCLS` (VIX close).
        """
    )

# Fetch
specs = st.session_state.series_specs
data_map = _fetch_series(specs) if specs else {}

# Harmonize -> single DataFrame
def _combine_frames(map_of_frames: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    frames = []
    for name, df in map_of_frames.items():
        if df is None or df.empty:
            continue
        # Coerce to numeric
        col = df.columns[0]
        s = pd.to_numeric(df[col], errors="coerce").rename(name)
        frames.append(s)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, axis=1)
    out = out.sort_index().dropna(how="all")
    return out

combined = _combine_frames(data_map)

# Apply date filter from top controls (in case series had different ranges)
if not combined.empty:
    combined = combined.loc[str(start_date): str(end_date)]

# Resample & Normalize
if not combined.empty:
    combined = _resample(combined, resample_rule, resample_how)
    base_date = combined.index.min() if len(combined) else None
    combined = _normalize(combined, mode=normalize_mode, base_date=base_date)

# -------------------------------
# Plot
# -------------------------------
st.markdown("### 📊 Chart")

if combined.empty:
    st.info("Add series from the sidebar and click **Add series**.")
else:
    fig = go.Figure()
    for col in combined.columns:
        fig.add_trace(go.Scatter(x=combined.index, y=combined[col], mode="lines", name=col))
    fig.update_layout(
        height=560,
        xaxis_title="Date",
        yaxis_title=("Value" if normalize_mode == "none" else f"Value ({normalize_mode})"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode="x unified",
        margin=dict(l=10, r=10, t=30, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Table & Export
    with st.expander("🔎 View data table / export"):
        st.dataframe(combined.tail(250))
        csv = combined.to_csv(index=True).encode("utf-8")
        st.download_button("💾 Download CSV", csv, file_name="macro_markets_combined.csv", mime="text/csv")

# -------------------------------
# Diagnostics
# -------------------------------
with st.expander("🧪 Connection diagnostics & raw shapes", expanded=False):
    if not data_map:
        st.write("No series fetched yet.")
    else:
        diag = []
        for k, v in data_map.items():
            rows = len(v) if isinstance(v, pd.DataFrame) else 0
            start = v.index.min() if rows else None
            end = v.index.max() if rows else None
            diag.append({"Series": k, "Rows": rows, "Start": start, "End": end})
        st.dataframe(pd.DataFrame(diag))

# -------------------------------
# Footer
# -------------------------------
st.markdown(
    """
---
**Notes**
- All sources are **free** and accessed anonymously. Some endpoints may throttle heavy usage.
- Results are cached per parameter set to keep the app responsive. Use the sidebar to change dates or normalization.
- For CSV/JSON URLs, ensure the link returns raw data (no authentication / HTML preview).
"""
)
