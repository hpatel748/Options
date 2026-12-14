"""Download historical end-of-day option chains from DoltHub's free `options` database.

DoltHub's SQL API times out on date-range scans of `option_chain`, so chains are
fetched one (ticker, date) at a time and cached as data/raw/chains/<TICKER>/<date>.csv.gz.
Re-running skips anything already downloaded, so an interrupted download can resume.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date

import pandas as pd
import requests
from tqdm import tqdm

from .config import CHAIN_DIR, UNDERLYING_DIR

API = "https://www.dolthub.com/api/v1alpha1/post-no-preference/options/master"

_session = requests.Session()


class DoltQueryError(RuntimeError):
    pass


def query(sql: str, retries: int = 5, timeout: float = 90) -> pd.DataFrame:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = _session.get(API, params={"q": sql}, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                raise DoltQueryError(f"HTTP {r.status_code}")
            r.raise_for_status()
            payload = r.json()
            if payload.get("query_execution_status") != "Success":
                raise DoltQueryError(payload.get("query_execution_message", "unknown error"))
            cols = [c["columnName"] for c in payload["schema"]]
            return pd.DataFrame(payload["rows"], columns=cols)
        except (requests.RequestException, DoltQueryError, ValueError) as e:
            last_err = e
            time.sleep(2 ** attempt)
    raise DoltQueryError(f"query failed after {retries} attempts: {last_err}\n{sql}")


def fetch_chain(ticker: str, day: str) -> pd.DataFrame:
    return query(
        f"SELECT * FROM option_chain WHERE date='{day}' AND act_symbol='{ticker}'"
    )


def _chain_path(ticker: str, day: str):
    return CHAIN_DIR / ticker / f"{day}.csv.gz"


def trading_days(ticker: str, start: str, end: str) -> list[str]:
    """Trading days from the yfinance price file (run the underlying download first).

    Querying DoltHub's volatility_history for dates is slow (30-60s per year), so we
    simply ask for every trading day; days without option data come back empty.
    """
    u = pd.read_parquet(UNDERLYING_DIR / f"{ticker}.parquet")
    d = pd.to_datetime(u["date"])
    d = d[(d >= start) & (d <= end)]
    return [x.strftime("%Y-%m-%d") for x in d]


def download_ticker(ticker: str, start: str, end: str, workers: int = 4) -> None:
    """Download every daily option chain for one ticker."""
    (CHAIN_DIR / ticker).mkdir(parents=True, exist_ok=True)
    days = trading_days(ticker, start, end)
    # A recent day may have been saved as empty before DoltHub published it: ask again.
    for d in days[-5:]:
        f = _chain_path(ticker, d)
        if f.exists() and pd.read_csv(f).empty:
            f.unlink()
    todo = [d for d in days if not _chain_path(ticker, d).exists()]
    print(f"{ticker}: {len(days)} trading days, {len(todo)} chains to download", flush=True)

    def work(day: str) -> tuple[str, int]:
        df = fetch_chain(ticker, day)
        # Written even when empty, so we don't re-query known-empty days.
        tmp = _chain_path(ticker, day).with_suffix(".tmp")
        df.to_csv(tmp, index=False, compression="gzip")
        tmp.replace(_chain_path(ticker, day))
        return day, len(df)

    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(work, d): d for d in todo}
        for fut in tqdm(as_completed(futures), total=len(futures), desc=ticker):
            try:
                fut.result()
            except DoltQueryError as e:
                failed.append(futures[fut])
                tqdm.write(f"  failed {ticker} {futures[fut]}: {str(e).splitlines()[0]}")
    if failed:
        print(f"{ticker}: {len(failed)} days failed; re-run to retry them.")


def download_all(tickers: list[str], start: str, end: str | None = None, workers: int = 4) -> None:
    end = end or date.today().isoformat()
    for t in tickers:
        download_ticker(t, start, end, workers=workers)
