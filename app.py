import io
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf


st.set_page_config(
    page_title="ETF Stochastic RSI Screener",
    page_icon="📈",
    layout="wide",
)

DEFAULT_ETFS = [
    "NSE:BANKCASE", "NSE:EQUAL200", "NSE:MOVALUE", "NSE:ECAPINSURE", "NSE:GROWWHOSPI",
    "NSE:DEFENCE", "NSE:INSUREIETF", "NSE:MOMMIDCAP", "NSE:MIDBANKADD", "NSE:GROWWPOWER",
    "NSE:INTERNET", "NSE:MAKEINDIA", "NSE:GROWWRAIL", "NSE:CPSEETF", "NSE:GOLDBEES",
    "NSE:HNGSNGBEES", "NSE:TOP10ADD", "NSE:TOP20", "NSE:MONQ50", "NSE:NIF100BEES",
    "NSE:NIFTY100EW", "NSE:LOWVOLIETF", "NSE:HDFCQUAL", "NSE:ALPHAETF", "NSE:MOMENTUM30",
    "NSE:HDFCMOMENT", "NSE:NXT100CASE", "NSE:NIFTYQLITY", "NSE:SBIVALETF", "NSE:NIFTYBEES",
    "NSE:EQUAL50ADD", "NSE:NV20IETF", "NSE:MONIFTY500", "NSE:HEALTHCARE", "NSE:MOMENTUM50",
    "NSE:MULTICAP", "NSE:VALUEAXIS", "NSE:ALPHA", "NSE:AUTOBEES", "NSE:BANKBEES",
    "NSE:MOCAPITAL", "NSE:CEMNTGROWW", "NSE:CHEMICAL", "NSE:COMMOIETF", "NSE:DIVOPPBEES",
    "NSE:ENERGY", "NSE:GROWWEV", "NSE:BFSI", "NSE:FMCGIETF", "NSE:HDFCGROWTH",
    "NSE:HEALTHIETF", "NSE:CONSUMBEES", "NSE:MODEFENCE", "NSE:MOREALTY", "NSE:SML100CASE",
    "NSE:HDFCSML250", "NSE:SMALL250", "NSE:PHARMABEES", "NSE:PVTBANIETF", "NSE:ITBEES",
    "NSE:INFRABEES", "NSE:ELM250", "NSE:METALIETF", "NSE:MOM100", "NSE:MID150BEES",
    "NSE:MID150", "NSE:SBIMIDMOM", "NSE:MIDCAP", "NSE:OILIETF", "NSE:JUNIORBEES",
    "NSE:MAFANG", "NSE:PSUBNKBEES", "NSE:HDFCBSE500", "NSE:MOLOWVOL", "NSE:MIDSELIETF",
    "NSE:SENSEXIETF", "NSE:SHARIABEES", "NSE:SILVERBEES",
]


def normalize_ticker(raw_symbol: str) -> str:
    """Convert exchange-prefixed symbols (e.g. NSE:NIFTYBEES) to Yahoo Finance format."""
    symbol = str(raw_symbol).strip().upper()
    if not symbol or symbol == "NAN":
        return ""
    if symbol.startswith("NSE:"):
        return f"{symbol.split(':', 1)[1].strip()}.NS"
    if symbol.startswith("BSE:"):
        return f"{symbol.split(':', 1)[1].strip()}.BO"
    return symbol


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder's RSI on a close price series."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Handle edge cases where avg_loss == 0 (all gains -> RSI 100) or avg_gain == 0 (all losses -> RSI 0)
    rsi = rsi.where(avg_loss != 0, 100.0)
    rsi = rsi.where(avg_gain != 0, 0.0)
    return rsi


def compute_stoch_rsi(
    close: pd.Series,
    rsi_period: int = 14,
    stoch_period: int = 14,
    k_smooth: int = 3,
    d_smooth: int = 3,
) -> pd.DataFrame:
    """Compute Stochastic RSI (%K and %D) from close prices."""
    rsi = compute_rsi(close, period=rsi_period)
    min_rsi = rsi.rolling(window=stoch_period, min_periods=stoch_period).min()
    max_rsi = rsi.rolling(window=stoch_period, min_periods=stoch_period).max()

    denom = (max_rsi - min_rsi).replace(0, np.nan)
    raw_stoch_rsi = ((rsi - min_rsi) / denom) * 100.0

    k = raw_stoch_rsi.rolling(window=k_smooth, min_periods=k_smooth).mean()
    d = k.rolling(window=d_smooth, min_periods=d_smooth).mean()

    return pd.DataFrame(
        {
            "Close": close,
            "RSI": rsi,
            "StochRSI_%K": k,
            "StochRSI_%D": d,
        }
    )


@st.cache_data(ttl=900, show_spinner=False)
def fetch_history(yf_ticker: str, period: str, interval: str) -> Optional[pd.Series]:
    """Fetch adjusted/close price series for a single ticker from Yahoo Finance."""
    try:
        df = yf.download(
            yf_ticker,
            period=period,
            interval=interval,
            progress=False,
            auto_adjust=True,
        )
        if df is None or df.empty:
            return None
        close = df["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close = close.dropna()
        return close if not close.empty else None
    except Exception:
        return None


def classify_signal(k_val: float, oversold: float, overbought: float) -> str:
    if pd.isna(k_val):
        return "Insufficient Data"
    if k_val <= oversold:
        return "Oversold"
    if k_val >= overbought:
        return "Overbought"
    return "Neutral"


def extract_tickers_from_excel(uploaded_file) -> list[str]:
    """Read tickers from the first non-empty column of an uploaded Excel file."""
    df = pd.read_excel(uploaded_file, header=None)
    if df.empty:
        return []
    # Use the first column; drop blanks and common header labels
    col = df.iloc[:, 0].dropna().astype(str).str.strip()
    tickers = [
        val
        for val in col
        if val and val.lower() not in {"symbol", "ticker", "etf", "etf symbol", "name"}
    ]
    # Deduplicate while preserving order
    return list(dict.fromkeys(tickers))


def main() -> None:
    st.title("📈 ETF Stochastic RSI Screener")
    st.caption(
        f"Tracking **{len(DEFAULT_ETFS)}** NSE ETFs — sorted from **lowest to highest** Stochastic RSI (%K)."
    )

    with st.sidebar:
        st.header("Parameters")
        rsi_period = st.number_input("RSI Period", min_value=2, max_value=100, value=14)
        stoch_period = st.number_input("Stochastic Period", min_value=2, max_value=100, value=14)
        k_smooth = st.number_input("%K Smoothing", min_value=1, max_value=20, value=3)
        d_smooth = st.number_input("%D Smoothing", min_value=1, max_value=20, value=3)

        st.divider()
        interval = st.selectbox("Interval", options=["1d", "1wk", "1mo"], index=0)
        period = st.selectbox("History Period", options=["3mo", "6mo", "1y", "2y"], index=2)

        st.divider()
        oversold = st.slider("Oversold Threshold", min_value=0, max_value=50, value=20)
        overbought = st.slider("Overbought Threshold", min_value=50, max_value=100, value=80)

    raw_tickers = DEFAULT_ETFS
    recalc = st.button("Recalculate Stochastic RSI", type="primary")

    if recalc or "results_df" not in st.session_state:
        results = []
        histories: dict[str, pd.DataFrame] = {}

        progress = st.progress(0, text="Fetching ETF data...")
        total = len(raw_tickers)

        for idx, raw_sym in enumerate(raw_tickers, start=1):
            yf_sym = normalize_ticker(raw_sym)
            progress.progress(idx / total, text=f"Processing {raw_sym} ({idx}/{total})...")

            close = fetch_history(yf_sym, period=period, interval=interval)
            if close is None or len(close) < (rsi_period + stoch_period + k_smooth + d_smooth):
                results.append(
                    {
                        "Symbol": raw_sym,
                        "Yahoo Ticker": yf_sym,
                        "Close": np.nan,
                        "RSI": np.nan,
                        "StochRSI %K": np.nan,
                        "StochRSI %D": np.nan,
                        "Signal": "No Data" if close is None else "Insufficient Data",
                        "Last Date": None,
                    }
                )
                continue

            ind_df = compute_stoch_rsi(
                close,
                rsi_period=int(rsi_period),
                stoch_period=int(stoch_period),
                k_smooth=int(k_smooth),
                d_smooth=int(d_smooth),
            )
            latest = ind_df.iloc[-1]
            k_val = float(latest["StochRSI_%K"]) if pd.notna(latest["StochRSI_%K"]) else np.nan
            d_val = float(latest["StochRSI_%D"]) if pd.notna(latest["StochRSI_%D"]) else np.nan
            rsi_val = float(latest["RSI"]) if pd.notna(latest["RSI"]) else np.nan
            close_val = float(latest["Close"])

            results.append(
                {
                    "Symbol": raw_sym,
                    "Yahoo Ticker": yf_sym,
                    "Close": round(close_val, 2),
                    "RSI": round(rsi_val, 2) if pd.notna(rsi_val) else np.nan,
                    "StochRSI %K": round(k_val, 2) if pd.notna(k_val) else np.nan,
                    "StochRSI %D": round(d_val, 2) if pd.notna(d_val) else np.nan,
                    "Signal": classify_signal(k_val, oversold, overbought),
                    "Last Date": ind_df.index[-1].strftime("%Y-%m-%d"),
                }
            )
            histories[raw_sym] = ind_df

        progress.empty()
        res_df = pd.DataFrame(results).sort_values(
            by="StochRSI %K", ascending=True, na_position="last"
        ).reset_index(drop=True)
        st.session_state["results_df"] = res_df
        st.session_state["histories"] = histories

    if "results_df" in st.session_state:
        res_df: pd.DataFrame = st.session_state["results_df"]
        histories: dict[str, pd.DataFrame] = st.session_state["histories"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total ETFs", len(res_df))
        c2.metric("Oversold", int((res_df["Signal"] == "Oversold").sum()))
        c3.metric("Overbought", int((res_df["Signal"] == "Overbought").sum()))
        c4.metric(
            "No / Insufficient Data",
            int(res_df["Signal"].isin(["No Data", "Insufficient Data"]).sum()),
        )

        top3_df = res_df.dropna(subset=["StochRSI %K"]).head(3)
        top3_symbols = set(top3_df["Symbol"].tolist())
        if not top3_df.empty:
            st.subheader("Top 3 Most Oversold ETFs")
            t_cols = st.columns(len(top3_df))
            for col, (_, row) in zip(t_cols, top3_df.iterrows()):
                col.metric(
                    label=f"#{ _ + 1 } {row['Symbol']}",
                    value=f"%K: {row['StochRSI %K']}",
                    delta=f"Close: ₹{row['Close']} | %D: {row['StochRSI %D']}",
                    delta_color="off",
                )

        signal_filter = st.multiselect(
            "Filter by Signal",
            options=["Oversold", "Neutral", "Overbought", "No Data", "Insufficient Data"],
            default=["Oversold", "Neutral", "Overbought"],
        )
        filtered_df = res_df[res_df["Signal"].isin(signal_filter)] if signal_filter else res_df

        def highlight_top3(row: pd.Series) -> list[str]:
            if row["Symbol"] in top3_symbols:
                return ["background-color: #d1fae5; color: #065f46; font-weight: 600"] * len(row)
            return [""] * len(row)

        st.dataframe(
            filtered_df.style.apply(highlight_top3, axis=1),
            use_container_width=True,
            hide_index=True,
        )

        csv_bytes = res_df.to_csv(index=False).encode("utf-8")
        excel_buf = io.BytesIO()
        with pd.ExcelWriter(excel_buf, engine="openpyxl") as writer:
            res_df.to_excel(writer, index=False, sheet_name="StochRSI")

        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "Download Results (CSV)",
            data=csv_bytes,
            file_name="etf_stoch_rsi.csv",
            mime="text/csv",
        )
        dl2.download_button(
            "Download Results (Excel)",
            data=excel_buf.getvalue(),
            file_name="etf_stoch_rsi.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

        if histories:
            st.subheader("ETF Stochastic RSI Chart")
            selected = st.selectbox("Select ETF", options=list(histories.keys()))
            if selected:
                chart_df = histories[selected][["StochRSI_%K", "StochRSI_%D"]].dropna()
                st.line_chart(chart_df)


if __name__ == "__main__":
    main()
