"""1-minute stock bars from Alpaca's free market-data API (full-market SIP feed, history since 2016).

    python -m optml.alpaca --symbol SPY --start 2016-01-01

Needs a free Alpaca account; put the paper-trading keys in .env (git-ignored):
    ALPACA_KEY_ID=...
    ALPACA_SECRET_KEY=...
The free plan cannot query the most recent 15 minutes. Bars are adjusted for splits and
dividends, kept for the regular session only, and cached in data/raw/minute/<SYMBOL>_alpaca_1m.parquet.
"""
from __future__ import annotations

import argparse
import time

import pandas as pd
import requests
from tqdm import tqdm

from .config import MINUTE_DIR, ROOT, TZ

URL = "https://data.alpaca.markets/v2/stocks/bars"


def keys() -> dict[str, str]:
    env = {}
    for line in (ROOT / ".env").read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip("'\"")
    return {"APCA-API-KEY-ID": env["ALPACA_KEY_ID"], "APCA-API-SECRET-KEY": env["ALPACA_SECRET_KEY"]}


def path(symbol: str):
    return MINUTE_DIR / f"{symbol}_alpaca_1m.parquet"


def download(symbol: str, start: str, end: str | None = None) -> pd.DataFrame:
    end_ts = pd.Timestamp(end, tz="UTC") if end else pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=16)
    head, rows, token = keys(), [], None
    months = pd.date_range(pd.Timestamp(start, tz="UTC"), end_ts, freq="MS")
    bar = tqdm(total=len(months) + 1, desc=symbol, unit="month")
    for a, b in zip([pd.Timestamp(start, tz="UTC"), *months], [*months, end_ts]):
        token = None
        while True:
            params = {"symbols": symbol, "timeframe": "1Min", "start": a.isoformat(), "end": b.isoformat(),
                      "limit": 10000, "feed": "sip", "adjustment": "all", "page_token": token}
            for attempt in range(5):
                r = requests.get(URL, headers=head, params=params, timeout=60)
                if r.status_code == 429 or r.status_code >= 500:
                    time.sleep(2 ** attempt)
                    continue
                r.raise_for_status()
                break
            js = r.json()
            rows += js.get("bars", {}).get(symbol, []) or []
            token = js.get("next_page_token")
            if not token:
                break
        bar.update(1)
    bar.close()
    df = pd.DataFrame(rows).rename(columns={"t": "time", "o": "Open", "h": "High", "l": "Low", "c": "Close",
                                            "v": "Volume", "n": "Trades", "vw": "VWAP"})
    df["time"] = pd.to_datetime(df["time"]).dt.tz_convert(TZ).dt.tz_localize(None)
    df = df.drop_duplicates("time").set_index("time").sort_index().between_time("09:30", "15:59")
    MINUTE_DIR.mkdir(parents=True, exist_ok=True)
    if path(symbol).exists():                     # add to the saved history, never shrink it
        old = pd.read_parquet(path(symbol))
        df = pd.concat([old[old.index < df.index.min()], df])
    df.to_parquet(path(symbol))
    return df


def load(symbol: str = "SPY") -> pd.DataFrame:
    return pd.read_parquet(path(symbol))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--symbol", default="SPY")
    p.add_argument("--start", default="2016-01-01")
    p.add_argument("--end", default=None)
    a = p.parse_args()
    df = download(a.symbol.upper(), a.start, a.end)
    print(f"{a.symbol}: {len(df):,} regular-session bars, {df.index.normalize().nunique()} days, "
          f"{df.index.min()} .. {df.index.max()} -> {path(a.symbol.upper())}")


if __name__ == "__main__":
    main()
