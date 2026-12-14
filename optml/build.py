"""Turn the raw downloads into one model-ready table.

    python -m optml.build

Output: data/processed/dataset.parquet with one row per (ticker, date, contract):
  * contract:   ticker, date, expiration, strike, is_call, dte, log_moneyness
  * market:     bid, ask, mid, spread_pct, iv, delta, gamma, theta, vega, rho
  * underlying: spot (as traded), returns, realized vol, ATM IV regime from the chain
  * rates:      risk-free rate
  * target:     mid_next = the same contract's mid at the NEXT snapshot date,
                plus next_date / gap_days (snapshots are not always 1 day apart)
                and spot_next for analysis.
Rows whose contract does not appear in the next snapshot have NaN targets
(kept so features stay complete; drop them when training).
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import bs_price, implied_vol
from .config import CHAIN_DIR, PROCESSED_DIR, START_DATE, TICKERS, UNDERLYING_DIR

KEY = ["ticker", "expiration", "strike", "is_call"]


def _dt(s: pd.Series) -> pd.Series:
    """Parse to one datetime resolution so merges line up across sources."""
    return pd.to_datetime(s).astype("datetime64[ns]")


def load_chains(ticker: str) -> pd.DataFrame:
    files = sorted(f for f in glob.glob(str(CHAIN_DIR / ticker / "*.csv.gz"))
                   if Path(f).name[:10] >= START_DATE)
    frames = [pd.read_csv(f) for f in files]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"act_symbol": "ticker", "vol": "iv"})
    df["date"] = _dt(df["date"])
    df["expiration"] = _dt(df["expiration"])
    df["is_call"] = (df["call_put"] == "Call").astype("int8")
    return df.drop(columns="call_put")


def clean_chains(df: pd.DataFrame) -> pd.DataFrame:
    n0 = len(df)
    df = df[(df["ask"] > 0) & (df["ask"] >= df["bid"]) & (df["bid"] >= 0)]
    df = df[df["expiration"] > df["date"]]
    df = df.drop_duplicates(["date", *KEY])
    print(f"  cleaning kept {len(df):,}/{n0:,} rows")
    return df.copy()


def underlying_features(ticker: str) -> pd.DataFrame:
    u = pd.read_parquet(UNDERLYING_DIR / f"{ticker}.parquet").sort_values("date")
    logret = np.log(u["adj_close"]).diff()
    out = pd.DataFrame({
        "date": _dt(u["date"]),
        "spot": u["close"],
        "spot_open": u["open"],
        "spot_high": u["high"],
        "spot_low": u["low"],
        "ret_1d": logret,
        "ret_5d": np.log(u["adj_close"]).diff(5),
        "ret_20d": np.log(u["adj_close"]).diff(20),
        "rv_10d": logret.rolling(10).std() * np.sqrt(252),
        "rv_20d": logret.rolling(20).std() * np.sqrt(252),
        "range_pct": (u["high"] - u["low"]) / u["close"],
        "log_volume": np.log1p(u["volume"]),
    })
    return out


def atm_iv_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ticker-level implied-vol regime computed from the chain itself.

    ATM IV per date = mean IV of the two strikes closest to spot (calls and puts)
    in the expiration closest to 30 days out (at least 7 days).
    """
    c = df[(df["dte"] >= 7) & df["iv"].between(0.01, 3.0)].copy()
    c["exp_dist"] = (c["dte"] - 30).abs()
    c = c[c["exp_dist"] == c.groupby("date")["exp_dist"].transform("min")]
    c["k_dist"] = (np.log(c["strike"] / c["spot"])).abs()
    c["k_rank"] = c.groupby("date")["k_dist"].rank(method="dense")
    atm = c[c["k_rank"] <= 2].groupby("date")["iv"].mean().sort_index()

    out = pd.DataFrame({"date": atm.index, "tk_iv_current": atm.values})
    week_ago = atm.reindex(atm.index - pd.Timedelta(days=7), method="ffill")
    out["tk_iv_week_ago"] = week_ago.values
    s = atm.copy()
    out["tk_iv_year_high"] = s.rolling("365D", min_periods=20).max().values
    out["tk_iv_year_low"] = s.rolling("365D", min_periods=20).min().values

    # Skew: IV of the ~25-delta put minus the ~25-delta call (same ~30d expiration).
    c["d_put"] = (c["delta"] + 0.25).abs().where(c["is_call"] == 0)
    c["d_call"] = (c["delta"] - 0.25).abs().where(c["is_call"] == 1)
    put25 = c.loc[c.dropna(subset=["d_put"]).groupby("date")["d_put"].idxmin(), ["date", "iv"]].set_index("date")["iv"]
    call25 = c.loc[c.dropna(subset=["d_call"]).groupby("date")["d_call"].idxmin(), ["date", "iv"]].set_index("date")["iv"]
    out["tk_skew"] = (put25 - call25).reindex(atm.index).values

    # Term structure: ATM IV of the nearest vs the farthest quoted expiration.
    a = df[(df["dte"] >= 5) & df["iv"].between(0.01, 3.0)].copy()
    a["k_dist"] = np.log(a["strike"] / a["spot"]).abs()
    a = a[a["k_dist"] == a.groupby(["date", "expiration"])["k_dist"].transform("min")]
    per_exp = a.groupby(["date", "expiration"])["iv"].mean().reset_index()
    near = per_exp.sort_values("expiration").groupby("date")["iv"].first()
    far = per_exp.sort_values("expiration").groupby("date")["iv"].last()
    out["tk_term"] = (near - far).reindex(atm.index).values
    return out


def vix_features() -> pd.DataFrame:
    v = pd.read_parquet(UNDERLYING_DIR / "vix.parquet")
    v["date"] = _dt(v["date"])
    return pd.DataFrame({
        "date": v["date"],
        "vix": v["vix"] / 100,
        "vix_short": v["vix9d"] / v["vix"] - 1,      # > 0: near-term stress
        "vix_term": v["vix3m"] / v["vix"] - 1,       # < 0: inverted (panic)
        "vix_chg_5d": np.log(v["vix"]).diff(5),
    })


def earnings_features(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Days until the next earnings reaction day; whether it falls before the next
    snapshot or before expiration. ETFs get 'no earnings' (far away, flags 0)."""
    path = UNDERLYING_DIR / "earnings.parquet"
    far = 120
    react = pd.Series(dtype="datetime64[ns]")
    if path.exists():
        e = pd.read_parquet(path)
        react = _dt(e.loc[e["ticker"] == ticker, "reaction_day"]).sort_values().reset_index(drop=True)
    if react.empty:
        return df.assign(days_to_earn=far, earn_in_gap=0, earn_before_exp=0)
    r = react.to_numpy()
    idx = np.searchsorted(r, df["date"].to_numpy(), side="right")      # first reaction day AFTER date
    nxt = pd.Series(np.where(idx < len(r), r[np.minimum(idx, len(r) - 1)], np.datetime64("NaT", "ns")),
                    index=df.index).astype("datetime64[ns]")
    days = (nxt - df["date"]).dt.days
    return df.assign(
        days_to_earn=days.fillna(far).clip(upper=far),
        earn_in_gap=(nxt <= df["next_date"]).astype("int8"),
        earn_before_exp=(nxt <= df["expiration"]).astype("int8"),
    )


MAX_PARITY_GAP = 0.01


def drop_stale_days(df: pd.DataFrame) -> pd.DataFrame:
    """Drop days whose option quotes don't match the stock's close.

    Put-call parity gives the stock price the options imply: C - P + K*exp(-rT).
    It normally agrees with the close to ~0.1%. A large gap means the option
    snapshot is stale, which a backtest would mistake for free money.
    """
    near = df[(df["dte"] <= 60) & ((df["strike"] / df["spot"] - 1).abs() < 0.5)]
    cp = near.pivot_table(index=["date", "expiration", "strike"], columns="is_call", values="mid").dropna().reset_index()
    cp = cp.merge(near.drop_duplicates(["date", "expiration"])[["date", "expiration", "spot", "rate", "dte"]],
                  on=["date", "expiration"])
    cp["implied"] = cp[1] - cp[0] + cp["strike"] * np.exp(-cp["rate"] * cp["dte"] / 365)
    cp["dist"] = (cp[1] - cp[0]).abs()                       # most reliable near the money
    g = cp.sort_values("dist").groupby("date").head(4).groupby("date")
    gap = (g["spot"].first() / g["implied"].median() - 1).abs()
    stale = gap.index[gap > MAX_PARITY_GAP]
    print(f"  dropped {len(stale)} day(s) with stale option quotes")
    return df[~df["date"].isin(stale)].copy()


def build_ticker(ticker: str, rates: pd.DataFrame) -> pd.DataFrame:
    print(f"{ticker}:")
    rates = rates.assign(date=_dt(rates["date"]))
    df = load_chains(ticker)
    if df.empty:
        print("  no chains downloaded")
        return df
    df = clean_chains(df)

    df["mid"] = (df["bid"] + df["ask"]) / 2
    df["spread_pct"] = (df["ask"] - df["bid"]) / df["mid"].where(df["mid"] > 0)
    df["dte"] = (df["expiration"] - df["date"]).dt.days

    # Inner join: drops snapshots taken on market holidays (stale quotes, no spot).
    n0 = df["date"].nunique()
    df = df.merge(underlying_features(ticker), on="date", how="inner")
    if df["date"].nunique() < n0:
        print(f"  dropped {n0 - df['date'].nunique()} non-trading snapshot date(s)")
    df = pd.merge_asof(df.sort_values("date"), rates.sort_values("date"), on="date", direction="backward")
    df = drop_stale_days(df)
    df = df.merge(atm_iv_features(df), on="date", how="left")
    df = pd.merge_asof(df.sort_values("date"), vix_features().sort_values("date"), on="date", direction="backward")
    df["log_moneyness"] = np.log(df["strike"] / df["spot"])
    df["intrinsic"] = np.where(df["is_call"] == 1,
                               (df["spot"] - df["strike"]).clip(lower=0),
                               (df["strike"] - df["spot"]).clip(lower=0))

    # Target: the same contract at the next snapshot date for this ticker.
    dates = np.sort(df["date"].unique())
    next_date = pd.Series(dates[1:], index=dates[:-1])
    df["next_date"] = df["date"].map(next_date)
    df["gap_days"] = (df["next_date"] - df["date"]).dt.days
    spot_by_date = df.groupby("date")["spot"].first()
    df["spot_next"] = df["next_date"].map(spot_by_date)
    df = earnings_features(df, ticker)

    nxt = df[["date", *KEY, "mid", "bid", "ask"]].rename(columns={
        "date": "next_date", "mid": "mid_next", "bid": "bid_next", "ask": "ask_next"})
    df = df.merge(nxt, on=["next_date", *KEY], how="left")
    df["target_source"] = np.where(df["mid_next"].notna(), "exact", "none")

    # DoltHub quotes a sparse strike grid that shifts daily, so many contracts are
    # not quoted at the next snapshot. Fill those from neighbouring strikes.
    interp = interpolate_next_mid(df)
    fill = df["mid_next"].isna() & interp.notna()
    df.loc[fill, "mid_next"] = interp[fill]
    df.loc[fill, "target_source"] = "interp"

    src = df["target_source"].value_counts(normalize=True)
    print(f"  {len(df):,} rows, {df['date'].nunique()} dates, targets: "
          f"{src.get('exact', 0):.0%} exact + {src.get('interp', 0):.0%} interpolated")
    return df


def interpolate_next_mid(df: pd.DataFrame) -> pd.Series:
    """Estimate each contract's next-snapshot mid from the next day's quotes.

    For the same expiration and option type on next_date, invert every quote to a
    Black-Scholes IV, interpolate IV (linear in strike) at our strike, and reprice
    with next-day spot and time to expiry. Only interpolates *between* quoted
    strikes, never extrapolates. Quoted strikes reproduce their exact mid.
    """
    q = df[["date", "expiration", "is_call", "strike", "mid", "spot", "dte", "rate"]].copy()
    q["biv"] = implied_vol(q["mid"], q["spot"], q["strike"], q["dte"] / 365, q["rate"], q["is_call"])
    q = q.dropna(subset=["biv"])
    groups = {k: g.sort_values("strike") for k, g in q.groupby(["date", "expiration", "is_call"])}

    out = pd.Series(np.nan, index=df.index)
    for (nd, exp, cp), rows in df.dropna(subset=["next_date"]).groupby(["next_date", "expiration", "is_call"]):
        g = groups.get((nd, exp, cp))
        if g is None or len(g) < 2:
            continue
        ks, ivs = g["strike"].to_numpy(), g["biv"].to_numpy()
        K = rows["strike"].to_numpy()
        inside = (K >= ks.min()) & (K <= ks.max())
        iv = np.where(inside, np.interp(K, ks, ivs), np.nan)
        spot1, rate1, dte1 = g["spot"].iloc[0], g["rate"].iloc[0], g["dte"].iloc[0]
        price = bs_price(spot1, K, dte1 / 365, iv, rate1, cp)
        out.loc[rows.index] = price
    return out


def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--tickers", nargs="+", default=TICKERS)
    p.add_argument("--out", default="dataset.parquet",
                   help="file name in data/processed (use another name for stocks kept out of training)")
    args = p.parse_args()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    rates = pd.read_parquet(UNDERLYING_DIR / "rates.parquet")
    rates["date"] = _dt(rates["date"])
    parts = [build_ticker(t, rates) for t in args.tickers]
    data = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    data = data.sort_values(["date", "ticker", "expiration", "strike", "is_call"]).reset_index(drop=True)
    out = PROCESSED_DIR / args.out
    data.to_parquet(out, index=False)
    print(f"\nwrote {out}: {len(data):,} rows x {data.shape[1]} cols, "
          f"{data['mid_next'].notna().sum():,} with targets, "
          f"{data['date'].min().date()} to {data['date'].max().date()}")


if __name__ == "__main__":
    main()
