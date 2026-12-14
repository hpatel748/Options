"""Does anything carry over to a stock the networks never saw?

    python -m optml.download --tickers AMD
    python -m optml.build --tickers AMD --out unseen_AMD.parquet
    python -m optml.unseen --ticker AMD

1. Pricing: the saved network vs Black-Scholes, given the next-day stock price,
   after the training and validation periods.
2. Picker: walk-forward, trained each month on the original tickers only, buying
   options on the unseen stock.
(The view tool and the dollar simulation take --ticker directly.)
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
import torch

from .config import TICKERS
from .features import FEATURES, VAL_END, add_features, filter_rows, load_raw
from .picker import FIRST_TEST, TOP_K, fit_ensemble, load, predict
from .stats import hac_t
from .predict import load_predictor
from .train import FrozenIV
from .cli import gpu, run


def pricing(ticker: str) -> None:
    df = filter_rows(add_features(load_raw(ticker)))
    df = df.dropna(subset=FEATURES + ["iv_own", "decay_usd", "emove_usd", "move_usd"])
    df = df[df["date"] > VAL_END].reset_index(drop=True)
    nn, bs = load_predictor(), FrozenIV()
    e = pd.DataFrame({name: np.abs(m.price_given_spot(df, df["spot_next"]) - df["mid_next"].to_numpy())
                      for name, m in [("nn", nn), ("bs", bs)]})
    e["date"] = df["date"]
    by_day = e.groupby("date")[["nn", "bs"]].mean()
    gain = by_day["bs"] - by_day["nn"]
    print(f"\n=== 1. PRICING {ticker}, {df['date'].min().date()} .. {df['date'].max().date()} "
          f"({len(df):,} rows, {len(by_day)} days) ===")
    print(f"average error: network ${e['nn'].mean():.3f}, Black-Scholes ${e['bs'].mean():.3f} "
          f"({(e['nn'].mean() / e['bs'].mean() - 1) * 100:+.1f}%)")
    print(f"network better on {(gain > 0).mean():.0%} of days, t-stat of daily gain {hac_t(gain, 5):+.2f}")


def picker(ticker: str, hold: int, device) -> None:
    train_all, new = load(hold), load(hold, ticker)
    assert ticker not in set(train_all["ticker"])
    parts = []
    for mo in pd.period_range(FIRST_TEST, new["date"].max(), freq="M"):
        test = new[(new["date"] >= mo.start_time) & (new["date"] <= mo.end_time)]
        if test.empty:
            continue
        ens = fit_ensemble(train_all[train_all["exit_date"] < mo.start_time], device=device)
        parts.append(test.assign(pred=predict(ens, test, device)))
    oos = pd.concat(parts)

    def top(n, asc=False):
        return oos.sort_values("pred", ascending=asc).groupby("date").head(n).groupby("date")["ret"].mean()

    rng = np.random.default_rng(0)
    draws = [oos.iloc[rng.permutation(len(oos))].groupby("date").head(TOP_K).groupby("date")["ret"].mean()
             for _ in range(20)]
    rnd = pd.concat(draws, axis=1).mean(axis=1)
    s = {"model top pick": top(1), f"model top {TOP_K}": top(TOP_K), f"model bottom {TOP_K}": top(TOP_K, True),
         "buy everything": oos.groupby("date")["ret"].mean()}
    rows = {k: {"avg_%": c.mean() * 100, "median_%": c.median() * 100, "win_%": (c > 0).mean() * 100,
                "t": hac_t(c, hold), "t_vs_random": hac_t(c - rnd, hold)} for k, c in s.items()}
    rows[f"random {TOP_K} (20 draws)"] = {
        "avg_%": rnd.mean() * 100, "median_%": np.mean([d.median() for d in draws]) * 100,
        "win_%": np.mean([(d > 0).mean() for d in draws]) * 100, "t": hac_t(rnd, hold), "t_vs_random": np.nan}
    rank = oos.groupby("date").apply(lambda g: g["pred"].corr(g["ret"], method="spearman"), include_groups=False)
    print(f"\n=== 2. PICKER on {ticker}, hold {hold} day(s), {oos['date'].min().date()} .. "
          f"{oos['date'].max().date()} ({oos['date'].nunique()} days, {len(oos) / oos['date'].nunique():.0f} options/day) ===")
    print(pd.DataFrame(rows).T.round(2).to_string())
    print(f"rank correlation of prediction and result: {rank.mean():+.3f} (t {hac_t(rank.dropna(), hold):+.2f})", flush=True)


def main() -> None:
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("--ticker", type=str.upper, required=True)
    p.add_argument("--hold", type=int, nargs="+", default=[1, 5])
    args = p.parse_args()
    if args.ticker in TICKERS:
        raise SystemExit(f"{args.ticker} was used in training")
    pricing(args.ticker)
    device = gpu()
    for h in args.hold:
        picker(args.ticker, h, device)


if __name__ == "__main__":
    run(main)
