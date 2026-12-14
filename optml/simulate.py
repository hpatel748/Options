"""Simulate one option trade per day over a recent period, in dollars.

    python -m optml.simulate --start 2026-11-09
    python -m optml.simulate --ticker AMD          # every rule trades AMD only (may be unseen in training)

Every trade: buy 1 contract at the ask, sell at the bid `hold` trading days later,
pay commission both ways. Rules are fixed in advance and use only same-day data:
  model  - the picker network's top option across all tickers, trained only on
           trades that had already closed before --start
  trend  - SPY at-the-money call if SPY rose over the last 5 days, else a put
  calls  - SPY at-the-money call every day
  coin   - SPY at-the-money call or put at random (average of 1,000 runs)
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
import torch

from .config import COMMISSION, DATA_DIR
from .features import FEATURE_SETS, FEATURES, add_features, load_raw
from .picker import fit_ensemble, make_labels, predict, tradable
from .view import ATM_BAND, MAX_DAY_SPREAD
from .cli import gpu, run



def usable_days(raw: pd.DataFrame, max_spread: float = MAX_DAY_SPREAD) -> pd.DataFrame:
    """Drop ticker-days whose near-the-money quotes are unusably wide."""
    near = raw[(raw["log_moneyness"].abs() <= ATM_BAND) & raw["dte"].between(21, 45)]
    ok = near.groupby(["ticker", "date"])["spread_pct"].median()
    ok = ok[ok <= max_spread].index
    return raw[pd.MultiIndex.from_frame(raw[["ticker", "date"]]).isin(ok)]


def atm(day: pd.DataFrame, is_call: int, ticker: str) -> pd.DataFrame:
    d = day[(day["ticker"] == ticker) & (day["is_call"] == is_call) & day["dte"].between(21, 45)
            & (day["log_moneyness"].abs() <= ATM_BAND)]
    return d.assign(dist=d["log_moneyness"].abs()).sort_values(["dist", "dte"]).head(1)


def finish(trades: pd.DataFrame) -> pd.DataFrame:
    t = trades.copy()
    t["cost"] = t["ask"] * 100 + COMMISSION
    t["pnl"] = (t["exit_bid"] - t["ask"]) * 100 - 2 * COMMISSION
    return t


def summary(t: pd.DataFrame) -> dict:
    p = t["pnl"].dropna()
    return {"trades": len(p), "unpriced": int(t["pnl"].isna().sum()), "wins": int((p > 0).sum()),
            "losses": int((p <= 0).sum()), "won_$": p[p > 0].sum(), "lost_$": p[p <= 0].sum(),
            "net_$": p.sum(), "return_on_cost_%": p.sum() / t.loc[p.index, "cost"].sum() * 100,
            "best_$": p.max(), "worst_$": p.min()}


def prepare(raw: pd.DataFrame, hold: int, max_spread: float = MAX_DAY_SPREAD) -> pd.DataFrame:
    lab = make_labels(usable_days(raw, max_spread), hold)
    lab = lab[lab["exit_date"].notna()]
    return tradable(add_features(lab), hold).dropna(subset=FEATURES).reset_index(drop=True)


def run(start: str, hold: int, device, only: str | None = None,
        max_spread: float = MAX_DAY_SPREAD) -> None:
    stock = only or "SPY"                                    # what trend / calls / coin trade
    raw = load_raw()
    df = prepare(raw, hold)
    train = df[(df["exit_date"] < start) & df["ret"].notna()]
    if only:
        raw = load_raw(only)
        df = prepare(raw, hold, max_spread)
    live = df[df["date"] >= start].copy()                   # choose BEFORE checking the exit price
    live["pred"] = predict(fit_ensemble(train, device=device, feats=FEATURE_SETS["chain"]), live, device)

    days = [g for _, g in live.groupby("date")]
    picks = {
        "model": pd.concat([g.sort_values("pred", ascending=False).head(1) for g in days]),
        "trend": pd.concat([atm(g, int(g.loc[g["ticker"] == stock, "ret_5d"].iloc[0] > 0), stock)
                            for g in days if (g["ticker"] == stock).any()]),
        "calls": pd.concat([atm(g, 1, stock) for g in days]),
    }
    puts = pd.concat([atm(g, 0, stock) for g in days])
    res = {k: finish(v) for k, v in picks.items()}
    spy = raw[(raw["ticker"] == stock) & (raw["date"] >= start)].groupby("date")["spot"].first()
    print(f"\n===== HOLD {hold} DAY(S) | entries {live['date'].min().date()} .. {live['date'].max().date()} "
          f"({len(days)} days) | trained on {len(train):,} closed trades | "
          f"{stock} {spy.iloc[0]:.0f} -> {spy.iloc[-1]:.0f} =====")
    print(pd.DataFrame({k: summary(v) for k, v in res.items()}).T.round(1).to_string())

    c, p = finish(picks["calls"]).set_index("date")["pnl"], finish(puts).set_index("date")["pnl"]
    both = pd.concat([c, p], axis=1, keys=["c", "p"]).dropna()
    flips = np.random.default_rng(0).random((1000, len(both))) < 0.5
    tot = np.where(flips, both["c"].to_numpy(), both["p"].to_numpy()).sum(1)
    print(f"coin flip: average net ${tot.mean():,.0f}, middle 90% of runs ${np.percentile(tot, 5):,.0f} to "
          f"${np.percentile(tot, 95):,.0f} ({len(both)} days)")

    cols = ["date", "exit_date", "ticker", "is_call", "strike", "expiration", "ask", "exit_bid", "pnl", "exit_source"]
    for k in ("model", "trend"):
        print(f"\n{k} trades:")
        print(res[k][cols].round(2).to_string(index=False))
        res[k][cols].to_csv(DATA_DIR / f"sim_{only + '_' if only else ''}{k}_hold{hold}.csv", index=False)


def main() -> None:
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2026-11-09")
    p.add_argument("--hold", type=int, nargs="+", default=[1, 5])
    p.add_argument("--ticker", type=str.upper, help="trade only this stock")
    p.add_argument("--max-day-spread", type=float, default=MAX_DAY_SPREAD,
                   help="with --ticker: skip days whose typical near-the-money spread is wider")
    args = p.parse_args()
    device = gpu()
    for h in args.hold:
        run(args.start, h, device, args.ticker, args.max_day_spread)


if __name__ == "__main__":
    run(main)
