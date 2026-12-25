import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import uvicorn
import yfinance as yf
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

BASE_DIR = Path(__file__).parent
PORTFOLIO_FILE = BASE_DIR / "portfolio.json"
INDEX_FILE = BASE_DIR / "index.html"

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
    symbol = str(raw_symbol).strip().upper()
    if symbol.startswith("NSE:"):
        return f"{symbol.split(':', 1)[1].strip()}.NS"
    if symbol.startswith("BSE:"):
        return f"{symbol.split(':', 1)[1].strip()}.BO"
    return symbol


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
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
    rsi = compute_rsi(close, period=rsi_period)
    min_rsi = rsi.rolling(window=stoch_period, min_periods=stoch_period).min()
    max_rsi = rsi.rolling(window=stoch_period, min_periods=stoch_period).max()
    denom = (max_rsi - min_rsi).replace(0, np.nan)
    raw_stoch = ((rsi - min_rsi) / denom) * 100.0
    k = raw_stoch.rolling(window=k_smooth, min_periods=k_smooth).mean()
    d = k.rolling(window=d_smooth, min_periods=d_smooth).mean()
    return pd.DataFrame({"Close": close, "RSI": rsi, "StochRSI_%K": k, "StochRSI_%D": d})


def fetch_history(yf_ticker: str, period: str, interval: str) -> Optional[pd.Series]:
    try:
        df = yf.download(yf_ticker, period=period, interval=interval, progress=False, auto_adjust=True)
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


def load_portfolio() -> list[dict]:
    if not PORTFOLIO_FILE.exists():
        return []
    try:
        data = json.loads(PORTFOLIO_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_portfolio(holdings: list[dict]) -> None:
    PORTFOLIO_FILE.write_text(json.dumps(holdings, indent=2), encoding="utf-8")


async def home(request: Request):
    return FileResponse(INDEX_FILE)


async def api_screener(request: Request):
    q = request.query_params
    rsi_period = int(q.get("rsi_period", 14))
    stoch_period = int(q.get("stoch_period", 14))
    k_smooth = int(q.get("k_smooth", 3))
    d_smooth = int(q.get("d_smooth", 3))
    interval = q.get("interval", "1d")
    period = q.get("period", "1y")
    oversold = float(q.get("oversold", 20))
    overbought = float(q.get("overbought", 80))

    rows = []
    for raw_sym in DEFAULT_ETFS:
        yf_sym = normalize_ticker(raw_sym)
        close = fetch_history(yf_sym, period=period, interval=interval)
        if close is None or len(close) < (rsi_period + stoch_period + k_smooth + d_smooth):
            rows.append(
                {
                    "symbol": raw_sym,
                    "yahoo_ticker": yf_sym,
                    "close": None,
                    "rsi": None,
                    "stoch_k": None,
                    "stoch_d": None,
                    "signal": "No Data" if close is None else "Insufficient Data",
                    "last_date": None,
                }
            )
            continue

        ind_df = compute_stoch_rsi(close, rsi_period, stoch_period, k_smooth, d_smooth)
        latest = ind_df.iloc[-1]
        k_val = float(latest["StochRSI_%K"]) if pd.notna(latest["StochRSI_%K"]) else None
        d_val = float(latest["StochRSI_%D"]) if pd.notna(latest["StochRSI_%D"]) else None
        rsi_val = float(latest["RSI"]) if pd.notna(latest["RSI"]) else None

        rows.append(
            {
                "symbol": raw_sym,
                "yahoo_ticker": yf_sym,
                "close": round(float(latest["Close"]), 2),
                "rsi": round(rsi_val, 2) if rsi_val is not None else None,
                "stoch_k": round(k_val, 2) if k_val is not None else None,
                "stoch_d": round(d_val, 2) if d_val is not None else None,
                "signal": classify_signal(k_val if k_val is not None else np.nan, oversold, overbought),
                "last_date": ind_df.index[-1].strftime("%Y-%m-%d"),
            }
        )

    rows.sort(key=lambda r: (r["stoch_k"] is None, r["stoch_k"] if r["stoch_k"] is not None else 0.0))
    return JSONResponse({"etfs": rows})


async def api_get_portfolio(request: Request):
    return JSONResponse({"portfolio": load_portfolio()})


async def api_add_portfolio(request: Request):
    body = await request.json()
    portfolio = load_portfolio()
    portfolio.append(
        {
            "symbol": str(body["symbol"]),
            "buy_price": round(float(body["buy_price"]), 2),
            "qty": int(body["qty"]),
            "purchase_date": str(body.get("purchase_date", "")),
            "sell_date": str(body.get("sell_date", "")),
        }
    )
    save_portfolio(portfolio)
    return JSONResponse({"ok": True, "portfolio": portfolio})


async def api_update_portfolio(request: Request):
    symbol = request.path_params["symbol"]
    body = await request.json()
    portfolio = load_portfolio()
    for item in portfolio:
        if item["symbol"] == symbol:
            item["sell_date"] = str(body.get("sell_date", ""))
    save_portfolio(portfolio)
    return JSONResponse({"ok": True, "portfolio": portfolio})


async def api_delete_portfolio(request: Request):
    symbol = request.path_params["symbol"]
    portfolio = [p for p in load_portfolio() if p["symbol"] != symbol]
    save_portfolio(portfolio)
    return JSONResponse({"ok": True, "portfolio": portfolio})


app = Starlette(
    routes=[
        Route("/", home, methods=["GET"]),
        Route("/api/screener", api_screener, methods=["GET"]),
        Route("/api/portfolio", api_get_portfolio, methods=["GET"]),
        Route("/api/portfolio", api_add_portfolio, methods=["POST"]),
        Route("/api/portfolio/{symbol:path}", api_update_portfolio, methods=["PATCH"]),
        Route("/api/portfolio/{symbol:path}", api_delete_portfolio, methods=["DELETE"]),
    ]
)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
