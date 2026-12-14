"""Underlying stock prices and the risk-free rate from Yahoo Finance (yfinance).

Yahoo's prices are split-adjusted, but historical option strikes are not:
an NVDA $1000 strike from before the 2024 10:1 split stays $1000 in the data.
So we rebuild the *as-traded* price by undoing every split that happened later.
"""
from __future__ import annotations

import pandas as pd
import yfinance as yf

from .config import UNDERLYING_DIR

RATE_SYMBOL = "^IRX"  # 13-week T-bill yield, in percent


def _history(symbol: str, start: str, end: str | None) -> pd.DataFrame:
    df = yf.Ticker(symbol).history(start=start, end=end, auto_adjust=False, actions=True)
    if df.empty:
        raise RuntimeError(f"yfinance returned no data for {symbol}")
    df.index = df.index.tz_localize(None).normalize()
    df.index.name = "date"
    return df


def fetch_underlying(ticker: str, start: str, end: str | None = None) -> pd.DataFrame:
    df = _history(ticker, start, end)
    splits = df["Stock Splits"].replace(0, 1.0)
    # Product of all split ratios strictly after each date.
    later_splits = splits[::-1].cumprod()[::-1].shift(-1).fillna(1.0)

    out = pd.DataFrame(index=df.index)
    for col in ["Open", "High", "Low", "Close"]:
        out[col.lower()] = df[col] * later_splits   # as traded that day
    out["volume"] = df["Volume"] / later_splits
    out["adj_close"] = df["Adj Close"]               # for return calculations
    out["dividend"] = df["Dividends"]
    out["split"] = df["Stock Splits"]
    return out.reset_index()


def fetch_risk_free_rate(start: str, end: str | None = None) -> pd.DataFrame:
    df = _history(RATE_SYMBOL, start, end)
    return pd.DataFrame({"date": df.index, "rate": df["Close"].values / 100.0})


def download_underlyings(tickers: list[str], start: str, end: str | None = None) -> None:
    UNDERLYING_DIR.mkdir(parents=True, exist_ok=True)
    for t in tickers:
        df = fetch_underlying(t, start, end)
        df.to_parquet(UNDERLYING_DIR / f"{t}.parquet", index=False)
        print(f"{t}: {len(df)} days of prices, {int((df['split'] > 0).sum())} split(s)")
    rates = fetch_risk_free_rate(start, end)
    rates.to_parquet(UNDERLYING_DIR / "rates.parquet", index=False)
    print(f"risk-free rate: {len(rates)} days")
    vix = fetch_vix(start, end)
    vix.to_parquet(UNDERLYING_DIR / "vix.parquet", index=False)
    print(f"VIX term structure: {len(vix)} days")
    earn = fetch_earnings([t for t in tickers if t not in ETFS])
    path = UNDERLYING_DIR / "earnings.parquet"
    if path.exists():                                # keep tickers not requested this time
        old = pd.read_parquet(path)
        earn = pd.concat([old[~old["ticker"].isin(tickers)], earn], ignore_index=True)
    earn.to_parquet(path, index=False)
    print(f"earnings: {len(earn)} dates for {earn['ticker'].nunique()} tickers")


ETFS = {"SPY", "QQQ", "IWM", "DIA"}


def fetch_vix(start: str, end: str | None = None) -> pd.DataFrame:
    """VIX9D / VIX / VIX3M closes: the market's fear level and its term structure."""
    cols = {}
    for sym, name in [("^VIX9D", "vix9d"), ("^VIX", "vix"), ("^VIX3M", "vix3m")]:
        cols[name] = _history(sym, start, end)["Close"]
    df = pd.DataFrame(cols).dropna().reset_index()
    return df


def fetch_earnings(tickers: list[str]) -> pd.DataFrame:
    """Earnings dates and the trading day the price reacts.

    Reports at/after 12:00 (usually 16:00, after the close) move the stock the
    NEXT trading day; morning reports move it the same day.
    """
    rows = []
    for t in tickers:
        e = yf.Ticker(t).get_earnings_dates(limit=40)
        for ts in e.index:
            ts = pd.Timestamp(ts)
            day = ts.tz_localize(None).normalize() if ts.tzinfo else ts.normalize()
            react = day + pd.offsets.BDay(1) if ts.hour >= 12 else day
            rows.append({"ticker": t, "earnings_time": ts.tz_localize(None) if ts.tzinfo else ts,
                         "reaction_day": react})
    return pd.DataFrame(rows, columns=["ticker", "earnings_time", "reaction_day"]).drop_duplicates(["ticker", "reaction_day"]).sort_values(["ticker", "reaction_day"])
