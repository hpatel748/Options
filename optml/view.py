"""View-based option picker: you say where SPY is going, it ranks the options to buy.

    python -m optml.view pick --move 2 --days 5            # SPY +2% over 5 trading days
    python -m optml.view pick --move -3 --days 10 --conf 0.5
    python -m optml.view backtest --days 5                 # how well the picks hold up

How it works
------------
Your view becomes a distribution for SPY's log-return over the holding period:
    r ~ Normal(log(1 + move), sigma),  sigma = realized vol * sqrt(days / 252) * (1 / conf)
(conf=1: as uncertain as a normal market; conf=2: twice as sure; conf=0.5: half as sure).

Every liquid option is repriced at 200 equally likely scenarios with
    exit_mid = BS(S * e^r, T - hold, iv_own + NN_d_iv(r))
where NN_d_iv is the trained network's implied-vol reaction to the move (spot-vol
dynamics). You buy at the ask and sell at exit_mid less half the spread.
Reported per option: return if the view is exactly right, probability of profit,
a bad case (the option's own 5th-percentile outcome) and the model's expected return.

Note: the network was trained on 1-day moves; for multi-day views its IV reaction is
applied to the cumulative move (IV responds mostly to the size of the move).
"""
from __future__ import annotations

import argparse

import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import baselines
from .features import FEATURES, add_features, load_raw
from .picker import MAX_SPREAD, MIN_MID, load as load_labeled
from .predict import load_predictor
from .train import FrozenIV
from .cli import run


ATM_BAND = 0.02          # "at-the-money" = strike within 2% of the stock price
MAX_DAY_SPREAD = 0.05    # skip days whose typical near-the-money spread is wider than this


def scenario_returns(df: pd.DataFrame, engine, move_pct, days: int, conf: float = 1.0,
                     dte_exit=None, n_scen: int = 200) -> dict[str, np.ndarray]:
    """Expected return, P(profit) and bad-case return per option under the view."""
    move = np.broadcast_to(np.asarray(move_pct, float), (len(df),))
    vol = df["rv_20d"].fillna(df["iv"]).to_numpy()
    sigma = vol * np.sqrt(days / 252) / max(conf, 1e-6)
    mu = np.log1p(move / 100)
    if dte_exit is None:
        dte_exit = df["dte"].to_numpy() - np.round(days * 7 / 5)
    dte_exit = np.maximum(np.asarray(dte_exit, float), 0.5)
    ask = df["ask"].to_numpy()
    half_spread = ((df["ask"] - df["bid"]) / df["mid"] / 2).to_numpy()
    s0 = df["spot"].to_numpy()

    def ret_at(r):
        d_iv = engine.d_iv(df, r)
        iv1 = np.clip(df["iv_own"].to_numpy() + d_iv, 0.01, 5.0)
        mid1 = baselines.bs_price(s0 * np.exp(r), df["strike"], dte_exit / 365, iv1, df["rate"], df["is_call"])
        return mid1 * (1 - half_spread) / ask - 1

    # Equal-probability scenarios at the quantiles of the view distribution.
    z = norm.ppf((np.arange(n_scen) + 0.5) / n_scen)
    rets = np.stack([ret_at(mu + sigma * x) for x in z])              # (scenarios, n)
    exp_ret = rets.mean(0)
    std_ret = rets.std(0)
    return {"exp_ret": exp_ret, "std_ret": std_ret, "risk_adj": exp_ret / np.maximum(std_ret, 1e-6),
            "p_profit": (rets > 0).mean(0),
            "bad_case": np.percentile(rets, 5, axis=0),               # this option's 1-in-20 outcome
            "at_view": ret_at(mu)}


def liquid(df: pd.DataFrame, days: int) -> pd.DataFrame:
    return df[(df["mid"] >= MIN_MID) & ((df["ask"] - df["bid"]) / df["mid"] <= MAX_SPREAD)
              & (df["dte"] >= days * 7 / 5 + 7) & df["iv"].between(0.01, 3.0)]



def pick(move: float, days: int, conf: float, top: int, ticker: str = "SPY") -> None:
    raw = load_raw(ticker)
    if raw.empty:
        raise SystemExit(f"no data for {ticker}")
    # Some snapshots have unusably wide quotes: use the latest day with normal ones.
    near = raw[(raw["log_moneyness"].abs() <= ATM_BAND) & raw["dte"].between(21, 45)]
    spread = near.groupby("date")["spread_pct"].median()
    good = spread.index[spread <= MAX_DAY_SPREAD]
    if len(good) == 0:
        raise SystemExit(f"no day with usable quotes for {ticker}")
    today, latest = good.max(), raw["date"].max()
    if today < latest:
        print(f"NOTE: quotes on {latest.date()} are unusable (spreads far too wide), "
              f"so this uses {today.date()}. Check live prices before acting.\n")
    cur = raw[raw["date"] == today].copy()
    cur["gap_days"] = cur["gap_days"].fillna(1)
    cur = liquid(add_features(cur), days).dropna(subset=FEATURES + ["iv_own"])
    nn = load_predictor()
    res = scenario_returns(cur, nn, move, days, conf)
    cur = cur.assign(**{k: v * 100 for k, v in res.items()})
    cur["type"] = np.where(cur["is_call"] == 1, "CALL", "PUT")
    spot = cur["spot"].iloc[0]
    cols = ["type", "strike", "expiration", "bid", "ask", "at_view", "p_profit", "bad_case", "exp_ret"]
    names = ["type", "strike", "expiration", "bid", "ask", "if view right %", "P(profit) %",
             "bad case %", "model expected %"]

    print(f"{today.date()}  {ticker} ${spot:.2f}  view: {move:+.1f}% over {days} trading days "
          f"(target ${spot * (1 + move / 100):.2f}, confidence x{conf:g})")
    print("Returns: bought at the ask, sold at the bid at the end of the hold.\n")

    # Best median return in the view backtest: the nearest-ATM option on the view's side, 3-6 weeks out.
    side = 1 if move > 0 else 0
    atm = cur[(cur["is_call"] == side) & cur["dte"].between(21, 45)
              & (cur["log_moneyness"].abs() <= ATM_BAND)].copy()
    atm["dist"] = atm["log_moneyness"].abs()
    rec = atm.sort_values(["dist", "dte"]).head(1)[cols]
    rec.columns = names
    print("RECOMMENDED: at-the-money option on your view's side (best typical return in backtests when the direction was right)")
    print(rec.round(2).to_string(index=False) if len(rec) else
          "  none: no liquid option within 2% of the stock price, 3-6 weeks out")

    agg = cur.sort_values("exp_ret", ascending=False).head(top)[cols]
    agg.columns = names
    print(f"\nAGGRESSIVE alternatives (highest model-expected return; higher average in backtests "
          f"but lower win rate, and 'model expected %' ran ~2-4x too optimistic):")
    print(agg.round(2).to_string(index=False))
    print("\nEverything here assumes your view. If the view is wrong, every long option loses; "
          "buying options without a view lost money in every backtest (python -m optml.picker backtest).")



def backtest(days: int, ticker: str = "SPY", test_start: str = "2026-07-01", draws: int = 5) -> None:
    """Feed views derived from the ACTUAL move and check what the picks really returned.

    All strategies are compared on the same days. The noisy view is averaged over
    several noise draws so one lucky draw cannot decide the result.
    """
    df = load_labeled(days, ticker)
    df = liquid(df[(df["ticker"] == ticker) & (df["date"] >= test_start)], days).reset_index(drop=True)
    spot = load_raw(ticker).groupby("date")["spot"].first()
    df["actual_move"] = (df["exit_date"].map(spot) / df["spot"] - 1) * 100
    day_move = df.groupby("date")["actual_move"].first()
    typical = day_move.abs().mean()
    engines = {"NN": load_predictor(), "BS": FrozenIV()}

    def noisy(seed):
        return day_move + np.random.default_rng(seed).normal(0, day_move.std(), len(day_move))

    views = {"exact view": [day_move], "noisy view": [noisy(i) for i in range(draws)],
             "direction only": [np.sign(day_move) * typical]}
    print(f"{ticker} hold {days} trading days | {df['date'].min().date()} .. {df['date'].max().date()} "
          f"| {len(df) / df['date'].nunique():.0f} liquid options/day | typical |move| {typical:.2f}%")

    def top(d, col):
        return d.sort_values(col, ascending=False).groupby("date").head(3).groupby("date")["ret"].mean()

    for vname, versions in views.items():
        runs = []
        for i, view in enumerate(versions):
            dv = df["date"].map(view).to_numpy()
            side = df[df["is_call"] == np.where(dv > 0, 1, 0)]
            atm = side[side["dte"].between(21, 45) & (side["log_moneyness"].abs() <= ATM_BAND)]
            atm = atm.assign(dist=-atm["log_moneyness"].abs())
            res = {"ATM option on view side": atm.sort_values("dist", ascending=False).groupby("date").head(1).groupby("date")["ret"].mean(),
                   "random option on view side": side.sample(frac=1, random_state=i).groupby("date").head(3).groupby("date")["ret"].mean()}
            for ename, eng in engines.items():
                r = scenario_returns(df, eng, dv, days, dte_exit=df["dte_exit"].to_numpy(), n_scen=40)
                d = df.assign(**r)
                res[f"top-3 expected return ({ename})"] = top(d, "exp_ret")
                res[f"top-3 risk-adjusted ({ename})"] = top(d, "risk_adj")
            runs.append(pd.DataFrame(res).dropna())          # same days for every strategy
        n = int(np.mean([len(r) for r in runs]))
        out = pd.DataFrame({k: {"avg_%": np.mean([r[k].mean() for r in runs]) * 100,
                                "median_%": np.mean([r[k].median() for r in runs]) * 100,
                                "win_%": np.mean([(r[k] > 0).mean() for r in runs]) * 100}
                            for k in runs[0].columns}).T
        print(f"\n=== {vname} ({n} common days) ===")
        print(out.round(1).to_string())


def main() -> None:
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["pick", "backtest"])
    p.add_argument("--move", type=float, help="your view: SPY move in %% over the hold")
    p.add_argument("--days", type=int, default=5, help="holding period in trading days")
    p.add_argument("--conf", type=float, default=1.0, help="confidence multiplier (higher = surer)")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--ticker", type=str.upper, default="SPY")
    args = p.parse_args()
    if args.cmd == "pick":
        if args.move is None:
            raise SystemExit("give your view with --move, e.g. --move 2 --days 5")
        pick(args.move, args.days, args.conf, args.top, args.ticker)
    else:
        backtest(args.days, args.ticker)


if __name__ == "__main__":
    run(main)
