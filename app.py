import io
import json
from datetime import date
from pathlib import Path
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
    """Compute Stochastic RSI from close prices."""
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


PORTFOLIO_FILE = Path(__file__).parent / "portfolio.json"


def load_portfolio() -> list[dict]:
    """Load saved portfolio holdings from portfolio.json."""
    if not PORTFOLIO_FILE.exists():
        return []
    try:
        data = json.loads(PORTFOLIO_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_portfolio(holdings: list[dict]) -> None:
    """Persist portfolio holdings to portfolio.json."""
    PORTFOLIO_FILE.write_text(json.dumps(holdings, indent=2), encoding="utf-8")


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

        tab_screener, tab_signals, tab_portfolio = st.tabs(
            ["📊 Screener", "🎯 Today's Signals", "💼 Portfolio"]
        )

        with tab_screener:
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

        portfolio = load_portfolio()
        held_symbols = {item["symbol"] for item in portfolio}
        price_lookup = res_df.set_index("Symbol").to_dict("index")

        with tab_signals:
            st.subheader("Top 3 Oversold ETFs to Buy (Not in Portfolio)")
            st.caption("Budget: ₹20,000 per ETF | Max 3 buys/day | Excludes ETFs already in your portfolio.")
            buy_df = res_df[
                (res_df["Signal"] == "Oversold") & (~res_df["Symbol"].isin(held_symbols))
            ].head(3).copy()

            if buy_df.empty:
                st.info("No new Oversold ETFs available outside your portfolio.")
            else:
                buy_df["Qty (₹20k)"] = (20000 // buy_df["Close"]).astype(int)
                buy_df["Order Value (₹)"] = (buy_df["Qty (₹20k)"] * buy_df["Close"]).round(2)
                st.dataframe(
                    buy_df[
                        ["Symbol", "Close", "StochRSI %K", "StochRSI %D", "Qty (₹20k)", "Order Value (₹)"]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )

            st.divider()
            st.subheader("Portfolio Sell / Overbought Alerts (Max 3 Sells/Day)")
            if not portfolio:
                st.info("Your portfolio is empty. Add ETFs in the Portfolio tab to track 5% profit and Overbought alerts.")
            else:
                alert_rows = []
                for item in portfolio:
                    sym = item["symbol"]
                    info = price_lookup.get(sym, {})
                    cur_price = info.get("Close", np.nan)
                    k_val = info.get("StochRSI %K", np.nan)
                    buy_price = item["buy_price"]
                    qty = item["qty"]
                    pnl_pct = ((cur_price - buy_price) / buy_price * 100.0) if pd.notna(cur_price) and buy_price > 0 else np.nan
                    pnl_amt = ((cur_price - buy_price) * qty) if pd.notna(cur_price) else np.nan

                    flags = []
                    if pd.notna(pnl_pct) and pnl_pct >= 5.0:
                        flags.append("🎯 5% Profit (SELL)")
                    if pd.notna(k_val) and k_val >= overbought:
                        flags.append("⚠️ Overbought")
                    if flags:
                        alert_rows.append(
                            {
                                "Symbol": sym,
                                "Buy Price": buy_price,
                                "Current Price": cur_price,
                                "Qty": qty,
                                "Profit %": round(pnl_pct, 2) if pd.notna(pnl_pct) else np.nan,
                                "Profit (₹)": round(pnl_amt, 2) if pd.notna(pnl_amt) else np.nan,
                                "StochRSI %K": k_val,
                                "Alert": " | ".join(flags),
                            }
                        )

                if not alert_rows:
                    st.success("None of your held ETFs have hit +5% profit or Overbought territory yet.")
                else:
                    alerts_df = pd.DataFrame(alert_rows).sort_values(by="Profit %", ascending=False)
                    st.dataframe(alerts_df, use_container_width=True, hide_index=True)

        with tab_portfolio:
            st.subheader("Add ETF to Portfolio")
            available_syms = [s for s in res_df["Symbol"].tolist() if s not in held_symbols]
            with st.form("add_etf_form", clear_on_submit=True):
                f1, f2, f3, f4 = st.columns(4)
                sel_sym = f1.selectbox("ETF Symbol", options=available_syms if available_syms else DEFAULT_ETFS)
                default_price = float(price_lookup.get(sel_sym, {}).get("Close") or 100.0)
                if pd.isna(default_price) or default_price <= 0:
                    default_price = 100.0
                buy_price_in = f2.number_input(
                    "Buy Price (₹)",
                    min_value=0.01,
                    value=round(default_price, 2),
                    step=0.5,
                    key="portfolio_buy_price",
                )
                default_qty = max(1, int(20000 // buy_price_in))
                qty_in = f3.number_input(
                    "Quantity",
                    min_value=1,
                    value=default_qty,
                    step=1,
                    key="portfolio_qty",
                )
                purchase_date_in = f4.date_input(
                    "Purchase Date",
                    value=date.today(),
                    key="portfolio_purchase_date",
                )
                submitted = st.form_submit_button("Save to Portfolio", type="primary")
                if submitted:
                    portfolio.append(
                        {
                            "symbol": sel_sym,
                            "buy_price": round(float(buy_price_in), 2),
                            "qty": int(qty_in),
                            "purchase_date": purchase_date_in.strftime("%Y-%m-%d"),
                            "sell_date": "",
                        }
                    )
                    save_portfolio(portfolio)
                    st.success(
                        f"Added {sel_sym} ({int(qty_in)} @ ₹{float(buy_price_in):.2f} on {purchase_date_in}) to portfolio."
                    )
                    st.rerun()

            st.subheader("Current Holdings")
            if not portfolio:
                st.info("No ETFs in your portfolio yet.")
            else:
                port_rows = []
                for item in portfolio:
                    sym = item["symbol"]
                    info = price_lookup.get(sym, {})
                    cur_price = info.get("Close", np.nan)
                    k_val = info.get("StochRSI %K", np.nan)
                    buy_price = item["buy_price"]
                    qty = item["qty"]
                    pnl_pct = ((cur_price - buy_price) / buy_price * 100.0) if pd.notna(cur_price) and buy_price > 0 else np.nan
                    pnl_amt = ((cur_price - buy_price) * qty) if pd.notna(cur_price) else np.nan

                    status = "Hold"
                    if pd.notna(pnl_pct) and pnl_pct >= 5.0:
                        status = "🎯 5% Profit"
                    elif pd.notna(k_val) and k_val >= overbought:
                        status = "⚠️ Overbought"

                    port_rows.append(
                        {
                            "Symbol": sym,
                            "Purchase Date": item.get("purchase_date", ""),
                            "Sell Date": item.get("sell_date", ""),
                            "Buy Price": buy_price,
                            "Current Price": cur_price,
                            "Qty": qty,
                            "Invested (₹)": round(buy_price * qty, 2),
                            "Profit %": round(pnl_pct, 2) if pd.notna(pnl_pct) else np.nan,
                            "Profit (₹)": round(pnl_amt, 2) if pd.notna(pnl_amt) else np.nan,
                            "StochRSI %K": k_val,
                            "Status": status,
                        }
                    )

                st.dataframe(pd.DataFrame(port_rows), use_container_width=True, hide_index=True)

                r1, r2 = st.columns(2)
                rem_sym = r1.selectbox("Select ETF to Sell / Remove", options=[p["symbol"] for p in portfolio])
                sell_date_in = r2.date_input("Sell Date", value=date.today(), key="portfolio_sell_date")
                b1, b2 = st.columns(2)
                if b1.button("Mark Sold (Save Sell Date)"):
                    for p in portfolio:
                        if p["symbol"] == rem_sym:
                            p["sell_date"] = sell_date_in.strftime("%Y-%m-%d")
                    save_portfolio(portfolio)
                    st.success(f"Marked {rem_sym} as sold on {sell_date_in}.")
                    st.rerun()
                if b2.button("Remove Selected ETF"):
                    updated = [p for p in portfolio if p["symbol"] != rem_sym]
                    save_portfolio(updated)
                    st.success(f"Removed {rem_sym} from portfolio.")
                    st.rerun()


if __name__ == "__main__":
    main()
