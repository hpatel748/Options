"""Picks checked against live (Yahoo, possibly ~15 min delayed) option quotes.

    python -m optml.live recent --ticker SPY    # pick from the last usable close, value it at today's price
    python -m optml.live pick --ticker SPY      # pick from the quotes right now and log it
    python -m optml.live score                  # value every logged pick at the current price

Buy at the ask, sell at the bid, $0.65 commission each way. The picker failed its
backtest: this is a paper-trading log, not advice.
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
import torch
import yfinance as yf
from scipy.stats import norm

from . import build
from .baselines import implied_vol
from .config import COMMISSION, DATA_DIR, TZ, UNDERLYING_DIR
from .features import FEATURE_SETS, FEATURES, add_features, load_raw
from .picker import MAX_SPREAD, MIN_MID, fit_ensemble, load, predict
from .simulate import usable_days
from .cli import gpu, run

LOG = DATA_DIR / "paper_trades.csv"
HOLDS = [1, 5]


def live_chain(ticker: str, expirations) -> tuple[pd.DataFrame, float]:
    """Live quotes for the given expirations, and the live stock price."""
    tk, parts, spot = yf.Ticker(ticker), [], np.nan
    for e in expirations:
        c = tk.option_chain(pd.Timestamp(e).strftime("%Y-%m-%d"))
        spot = float(c.underlying["regularMarketPrice"])
        if c.underlying.get("marketState") != "REGULAR":
            print(f"NOTE: market state is {c.underlying.get('marketState')}; quotes may be old")
        for d, k in [(c.calls, 1), (c.puts, 0)]:
            parts.append(d[["strike", "bid", "ask", "volume", "openInterest"]].assign(expiration=pd.Timestamp(e), is_call=k))
    q = pd.concat(parts, ignore_index=True)
    return q[(q["bid"] > 0) & (q["ask"] >= q["bid"])], spot


def candidates(df: pd.DataFrame, hold: int) -> pd.DataFrame:
    """Same filters as the picker."""
    return df[(df["mid"] >= MIN_MID) & ((df["ask"] - df["bid"]) / df["mid"] <= MAX_SPREAD)
              & (df["dte"] >= hold + 7) & df["iv"].between(0.01, 3.0)].dropna(subset=FEATURES).copy()


def score_rows(train_to, rows: pd.DataFrame, hold: int, device) -> pd.DataFrame:
    """Predicted return from networks trained only on trades closed by `train_to`."""
    hist = load(hold)
    ens = fit_ensemble(hist[hist["exit_date"] <= train_to], device=device, feats=FEATURE_SETS["chain"])
    return rows.assign(pred=predict(ens, rows, device) * 100).sort_values("pred", ascending=False)


def show(df: pd.DataFrame, cols: list[str]) -> None:
    d = df.assign(type=np.where(df["is_call"] == 1, "CALL", "PUT"), expiration=df["expiration"].dt.date)
    print(d[["type", "strike", "expiration", *cols]].round(2).to_string(index=False))



def recent(ticker: str, device) -> None:
    raw = load_raw(ticker)
    day = usable_days(raw)["date"].max()
    chain = add_features(raw[raw["date"] == day].assign(gap_days=1))
    live, spot = live_chain(ticker, sorted(chain["expiration"].unique()))
    live = live.rename(columns={"bid": "bid_now", "ask": "ask_now"})[["expiration", "strike", "is_call", "bid_now", "ask_now"]]
    print(f"{ticker}: picked from the {day.date()} close (stock ${chain['spot'].iloc[0]:.2f}); now "
          f"{pd.Timestamp.now(tz=TZ):%Y-%m-%d %H:%M} New York, stock ${spot:.2f}")
    for hold in HOLDS:
        c = score_rows(day, candidates(chain, hold), hold, device).merge(live, how="left", on=["expiration", "strike", "is_call"])
        c["ret_now_%"] = ((c["bid_now"] * 100 - COMMISSION) / (c["ask"] * 100 + COMMISSION) - 1) * 100
        c["pnl_$"] = (c["bid_now"] - c["ask"]) * 100 - 2 * COMMISSION
        ok = c.dropna(subset=["ret_now_%"])
        print(f"\n--- {hold}-day model: top 5 of {len(c)} options ({len(c) - len(ok)} without a live quote) ---")
        show(c.head(5), ["ask", "bid_now", "pnl_$", "ret_now_%", "pred"])
        top = c.iloc[0]
        print(f"top pick beat {(ok['ret_now_%'] < top['ret_now_%']).mean():.0%} of the options | all: average "
              f"{ok['ret_now_%'].mean():+.1f}%, calls {ok.loc[ok['is_call'] == 1, 'ret_now_%'].mean():+.1f}%, "
              f"puts {ok.loc[ok['is_call'] == 0, 'ret_now_%'].mean():+.1f}%, profitable {(ok['ret_now_%'] > 0).mean():.0%} | "
              f"rank correlation {ok['pred'].corr(ok['ret_now_%'], method='spearman'):+.2f}")



def live_rows(ticker: str) -> tuple[pd.DataFrame, float]:
    """Today's live quotes turned into the same kind of rows the networks were trained on."""
    raw = load_raw(ticker)
    today = pd.Timestamp.now(tz=TZ).tz_localize(None).normalize()
    tmpl = raw[raw["date"] == usable_days(raw)["date"].max()]
    # Same shape as the training snapshots: ~4 expirations, same strikes relative to the stock.
    listed = pd.to_datetime(pd.Series(yf.Ticker(ticker).options))
    dte = (listed - today).dt.days
    exps = sorted({listed[(dte - d).abs().idxmin()] for d in tmpl["dte"].unique()})
    q, live_spot = live_chain(ticker, exps)
    q["mid"], q["dte"] = (q["bid"] + q["ask"]) / 2, (q["expiration"] - today).dt.days
    u = pd.read_parquet(UNDERLYING_DIR / f"{ticker}.parquet")
    if pd.Timestamp(u["date"].max()) != today:
        raise SystemExit(f"refresh prices first: python -m optml.download --tickers {ticker}")
    rates = pd.read_parquet(UNDERLYING_DIR / "rates.parquet")
    rate = rates["rate"].iloc[-1]

    # Sanity check: the stock price the option quotes imply (parity, no dividends) must be
    # close to the live price. The training data used the stock's own price, so the model does too.
    cp = q.pivot_table(index=["expiration", "strike", "dte"], columns="is_call", values="mid").dropna().reset_index()
    cp = cp[cp["dte"] == cp["dte"].min()]
    cp["implied"] = cp[1] - cp[0] + cp["strike"] * np.exp(-rate * cp["dte"] / 365)
    implied = float(cp.loc[(cp[1] - cp[0]).abs().nsmallest(6).index, "implied"].median())
    spot = live_spot
    print(f"stock: ${live_spot:.2f} live, ${implied:.2f} implied by the option quotes")
    if abs(implied / live_spot - 1) > build.MAX_PARITY_GAP:
        raise SystemExit("option quotes do not match the stock: stale, not picking")

    keep = []
    for _, g in q.groupby(["expiration", "is_call"]):
        ks = g["strike"].to_numpy()
        want = spot * np.exp(tmpl["log_moneyness"].unique())
        near = np.unique(np.abs(ks[:, None] - want[None]).argmin(0))
        keep.append(g.iloc[near])
    q = pd.concat(keep, ignore_index=True).drop(columns=["volume", "openInterest"])

    # IV and Greeks in the training data's convention: its IV differs from ours by a
    # small, steady amount that depends on type and expiry length.
    hist = add_features(raw[raw["date"] >= raw["date"].max() - pd.Timedelta(days=21)].assign(gap_days=1))
    hist = hist[hist["log_moneyness"].abs() < 0.1]
    off = (hist["iv"] - hist["iv_own"]).groupby(hist["is_call"]).median()
    s = (implied_vol(q["mid"], spot, q["strike"], q["dte"] / 365, rate, q["is_call"]) + q["is_call"].map(off)).to_numpy()
    K, T, call = q["strike"].to_numpy(), q["dte"].to_numpy() / 365, q["is_call"].to_numpy() == 1
    d1 = (np.log(spot / K) + (rate + s * s / 2) * T) / (s * np.sqrt(T))
    d2, disc = d1 - s * np.sqrt(T), K * np.exp(-rate * T)
    q = q.assign(ticker=ticker, date=today, iv=s,
                 delta=norm.cdf(d1) - ~call, gamma=norm.pdf(d1) / (spot * s * np.sqrt(T)),
                 vega=spot * norm.pdf(d1) * np.sqrt(T) / 100,
                 theta=(-spot * norm.pdf(d1) * s / 2 / np.sqrt(T)
                        - rate * disc * np.where(call, norm.cdf(d2), -norm.cdf(-d2))) / 365,
                 rho=np.where(call, T * disc * norm.cdf(d2), -T * disc * norm.cdf(-d2)) / 100)
    q = q.dropna(subset=["iv"]).drop(columns=["mid", "dte"])

    # Run history + live rows through the normal dataset builder (in memory only).
    old_chains, old_under = build.load_chains, build.underlying_features

    def under(t):
        f = old_under(t)
        f.loc[f["date"] == today, "spot"] = spot
        return f

    build.load_chains = lambda t: pd.concat([old_chains(t), q], ignore_index=True)
    build.underlying_features = under
    try:
        full = build.build_ticker(ticker, rates)
    finally:
        build.load_chains, build.underlying_features = old_chains, old_under
    cur = full[full["date"] == today].copy()
    cur["gap_days"] = 3 if today.day_of_week == 4 else 1
    return add_features(cur), live_spot


def pick(ticker: str, device) -> None:
    cur, live_spot = live_rows(ticker)
    now = pd.Timestamp.now(tz=TZ).tz_localize(None)
    if cur.empty:
        raise SystemExit("no usable live rows")
    new = []
    for hold in HOLDS:
        c = score_rows(now.normalize(), candidates(cur, hold), hold, device)
        print(f"\n--- {hold}-day model, {now:%Y-%m-%d %H:%M} New York: top 5 of {len(c)} options ---")
        show(c.head(5), ["bid", "ask", "delta", "iv", "pred"])
        t = c.iloc[0]
        new.append({"picked_at": f"{now:%Y-%m-%d %H:%M}", "hold_days": hold, "ticker": ticker,
                    "is_call": int(t["is_call"]), "strike": t["strike"], "expiration": t["expiration"].date(),
                    "stock": round(live_spot, 2), "bid": t["bid"], "ask": t["ask"], "pred_%": round(t["pred"], 2)})
    log = pd.DataFrame(new)
    if LOG.exists():
        log = pd.concat([pd.read_csv(LOG), log], ignore_index=True)
    log.to_csv(LOG, index=False)
    print(f"\nlogged to {LOG}")


def score() -> None:
    if not LOG.exists():
        raise SystemExit("no logged picks yet")
    log = pd.read_csv(LOG, parse_dates=["expiration"])
    for (t, e), g in log.groupby(["ticker", "expiration"]):
        try:
            q, spot = live_chain(t, [e])
        except ValueError:
            continue                                         # expired: no quotes any more
        q = q.set_index(["strike", "is_call"])["bid"]
        log.loc[g.index, "bid_now"] = [q.get((r.strike, r.is_call), np.nan) for r in g.itertuples()]
        log.loc[g.index, "stock_now"] = spot
    log["pnl_$"] = (log["bid_now"] - log["ask"]) * 100 - 2 * COMMISSION
    log["ret_%"] = log["pnl_$"] / (log["ask"] * 100 + COMMISSION) * 100
    print(log.round(2).to_string(index=False))


def main() -> None:
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["recent", "pick", "score"])
    p.add_argument("--ticker", type=str.upper, default="SPY")
    args = p.parse_args()
    device = gpu()
    if args.cmd == "score":
        score()
    else:
        {"recent": recent, "pick": pick}[args.cmd](args.ticker, device)


if __name__ == "__main__":
    run(main)
