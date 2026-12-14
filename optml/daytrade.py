"""Backtest classic day-trading rules on SPY 1-minute bars (Alpaca, 2016 on).

    python -m optml.alpaca --symbol SPY          # data first
    python -m optml.daytrade

Everything below was fixed BEFORE any result was seen.

Split by time:  train 2016-2021 (choose each rule's settings)  |  val 2022-2023  |  test 2024-now (scored once)

Rules (one direction at a time, flat by the close, signals on a bar's close, entry at the NEXT bar's open):
  1. Opening-range breakout: range = first N minutes (N = 5, 15, 30). First close above the high -> long,
     below the low -> short. Stop at the other side of the range; target R x risk (R = 1, 2, or none).
  2. Gap: overnight gap >= g (0.25%, 0.5%, 1%). Enter at 9:35.
     fade: bet the gap closes (target = previous close, stop = the gap's size again); go: bet it extends
     (stop = previous close). Exit at noon or at the close.
  3. VWAP reversion: 10:00-15:00, price >= d bp (15, 25, 40) away from the day's VWAP -> bet on a return.
     Exit when VWAP is reached, after H minutes (30, 60), or at a stop d bp further away.
  4. Intraday momentum (Gao, Han, Li & Zhou 2018): sign of the return from the previous close to 10:00
     (or to 15:30) -> hold 15:30 to the close in that direction. Skips half days.

Returns are in basis points of SPY, minus COST_BPS per round trip (a near-the-money option costs about
this much in stock terms: ~$0.03 spread / 0.5 delta + commissions). Stops fill at the stop price, or at
the bar's open if it gapped through; if the stop and the target are both inside one bar, the stop counts.

PASS (per rule, its train-chosen settings): test average daily P&L > 0 with t > 2.5 (4 rules tested),
AND validation average daily P&L > 0.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .alpaca import load
from .config import COST_BPS

TRAIN_END, VAL_END = "2021-12-31", "2023-12-31"
T_PASS = 2.5



def days(df: pd.DataFrame) -> list[dict]:
    out, prev_close = [], np.nan
    for d, g in df.groupby(df.index.normalize()):
        m = ((g.index.hour - 9) * 60 + g.index.minute - 30).to_numpy()
        vw = g["VWAP"].fillna(g["Close"]).to_numpy()
        v = g["Volume"].to_numpy().astype(float)
        out.append({"day": d, "m": m, "o": g["Open"].to_numpy(), "h": g["High"].to_numpy(),
                    "l": g["Low"].to_numpy(), "c": g["Close"].to_numpy(),
                    "vwap": np.cumsum(vw * v) / np.maximum(np.cumsum(v), 1), "prev": prev_close,
                    "full": m[-1] >= 389 and m[0] == 0})
        prev_close = g["Close"].iloc[-1]
    return out


def trade(D: dict, i: int, side: int, stop: float, target: float | None, last: int) -> tuple[float, int]:
    """Enter at bar i's open, manage the stop/target through bar `last`; return (bp, exit bar)."""
    o, h, l, c = D["o"], D["h"], D["l"], D["c"]
    entry = o[i]
    for j in range(i, last + 1):
        if side > 0:
            if l[j] <= stop:
                px = min(stop, o[j]) if j > i else min(stop, entry)
                return (px / entry - 1) * 1e4, j
            if target is not None and h[j] >= target:
                return (max(target, o[j] if j > i else target) / entry - 1) * 1e4, j
        else:
            if h[j] >= stop:
                px = max(stop, o[j]) if j > i else max(stop, entry)
                return (1 - px / entry) * 1e4, j
            if target is not None and l[j] <= target:
                return (1 - min(target, o[j] if j > i else target) / entry) * 1e4, j
    return side * (c[last] / entry - 1) * 1e4, last


def bar_at(D: dict, minute: int) -> int | None:
    k = np.searchsorted(D["m"], minute)
    return int(k) if k < len(D["m"]) else None


# Rules: each returns a list of trade bp for one day.

def orb(D, n, r):
    m, c = D["m"], D["c"]
    first = m < n
    if first.sum() < max(n // 2, 1) or len(m) < n + 5:
        return []
    hi, lo = D["h"][first].max(), D["l"][first].min()
    last = len(m) - 1
    for k in range(int(first.sum()), last - 1):
        if m[k] > 360:                                   # no new entries after 15:30
            break
        side = 1 if c[k] > hi else -1 if c[k] < lo else 0
        if side:
            i = k + 1
            stop = lo if side > 0 else hi
            risk = abs(D["o"][i] - stop)
            if risk <= 0 or (side > 0 and D["o"][i] <= stop) or (side < 0 and D["o"][i] >= stop):
                return []
            tgt = None if r == 0 else D["o"][i] + side * r * risk
            return [trade(D, i, side, stop, tgt, last)[0]]
    return []


def gap(D, g, mode, until):
    if np.isnan(D["prev"]):
        return []
    gp = D["o"][0] / D["prev"] - 1
    i = bar_at(D, 5)
    if abs(gp) < g or i is None:
        return []
    last = (bar_at(D, 150) or len(D["m"])) - 1 if until == "noon" else len(D["m"]) - 1
    last = min(max(last, i), len(D["m"]) - 1)
    e, dist = D["o"][i], abs(D["o"][i] - D["prev"])
    if mode == "fade":
        side = -np.sign(gp)
        if (side > 0 and e >= D["prev"]) or (side < 0 and e <= D["prev"]):
            return []                                    # gap already closed before entry
        return [trade(D, i, side, e - side * dist, D["prev"], last)[0]]
    side = np.sign(gp)
    return [trade(D, i, side, D["prev"], None, last)[0]]


def vwap_rev(D, d, hold):
    m, c, vw = D["m"], D["c"], D["vwap"]
    out, k, last = [], bar_at(D, 30), len(m) - 1
    while k is not None and k < last - 1 and m[k] <= 330:
        dev = (c[k] / vw[k] - 1) * 1e4
        if abs(dev) >= d:
            i, side = k + 1, -int(np.sign(dev))
            e = D["o"][i]
            stop = e * (1 - side * d / 1e4)
            end = min((bar_at(D, m[i] + hold) or last), last)
            # target = the VWAP at signal time (known then)
            tgt = vw[k]
            if (side > 0 and tgt <= e) or (side < 0 and tgt >= e):
                k += 1
                continue
            bp, j = trade(D, i, side, stop, tgt, end)
            out.append(bp)
            k = j + 1
        else:
            k += 1
    return out


def momentum(D, window):
    if not D["full"] or np.isnan(D["prev"]):
        return []
    i30 = bar_at(D, 360)
    sig_bar = (bar_at(D, 30) if window == "to 10:00" else i30)
    if i30 is None or sig_bar is None:
        return []
    sig = D["c"][sig_bar - 1] / D["prev"] - 1          # return through the bar before 10:00 / 15:30
    if sig == 0:
        return []
    side = int(np.sign(sig))
    return [side * (D["c"][-1] / D["o"][i30] - 1) * 1e4]


RULES = {
    "opening-range breakout": (orb, {"n": [5, 15, 30], "r": [1, 2, 0]}),
    "gap": (gap, {"g": [0.0025, 0.005, 0.01], "mode": ["fade", "go"], "until": ["noon", "close"]}),
    "VWAP reversion": (vwap_rev, {"d": [15, 25, 40], "hold": [30, 60]}),
    "intraday momentum": (momentum, {"window": ["to 10:00", "to 15:30"]}),
}



def daily(D_all, fn, kw) -> pd.DataFrame:
    rows = []
    for D in D_all:
        t = fn(D, **kw)
        rows.append({"day": D["day"], "pnl": sum(x - COST_BPS for x in t), "n": len(t),
                     "wins": sum(x - COST_BPS > 0 for x in t), "trades": t})
    return pd.DataFrame(rows).set_index("day")


def summary(p: pd.DataFrame) -> dict:
    t = np.array([x - COST_BPS for ts in p["trades"] for x in ts])
    d = p["pnl"]
    eq = d.cumsum()
    return {"days": len(d), "trades": len(t), "win_%": (t > 0).mean() * 100 if len(t) else np.nan,
            "avg_win_bp": t[t > 0].mean() if (t > 0).any() else np.nan,
            "avg_loss_bp": t[t <= 0].mean() if (t <= 0).any() else np.nan,
            "per_trade_bp": t.mean() if len(t) else np.nan, "total_%": d.sum() / 100,
            "max_drawdown_%": (eq - eq.cummax()).min() / 100,
            "sharpe": d.mean() / d.std() * np.sqrt(252) if d.std() > 0 else np.nan,
            "t": d.mean() / d.std() * np.sqrt(len(d)) if d.std() > 0 else np.nan}


def parts(p):
    return p[p.index <= TRAIN_END], p[(p.index > TRAIN_END) & (p.index <= VAL_END)], p[p.index > VAL_END]


def main() -> None:
    df = load("SPY")
    D_all = days(df)
    print(f"SPY 1-minute bars: {len(D_all)} days {D_all[0]['day']:%Y-%m-%d} .. {D_all[-1]['day']:%Y-%m-%d}, "
          f"cost {COST_BPS} bp per trade")

    # Reference: hold SPY from the open to the close every day.
    ref = pd.DataFrame({"day": [D["day"] for D in D_all],
                        "pnl": [(D["c"][-1] / D["o"][0] - 1) * 1e4 - COST_BPS for D in D_all]}).set_index("day")
    ref["trades"] = [[x + COST_BPS] for x in ref["pnl"]]
    report = {}
    for name, (fn, grid) in RULES.items():
        combos = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
        runs = {}
        for kw in combos:
            runs[str(kw)] = (kw, daily(D_all, fn, kw))
        train_sharpe = {k: summary(parts(p)[0])["sharpe"] for k, (kw, p) in runs.items()}
        best = max(train_sharpe, key=lambda k: -np.inf if np.isnan(train_sharpe[k]) else train_sharpe[k])
        kw, p = runs[best]
        tr, va, te = parts(p)
        s = {"train": summary(tr), "val": summary(va), "test": summary(te)}
        ok = s["test"]["t"] > T_PASS and s["test"]["per_trade_bp"] > 0 and s["val"]["total_%"] > 0
        report[name] = ok
        print(f"\n===== {name}: settings chosen on train = {kw} "
              f"(train Sharpe of all {len(combos)} settings: {min(train_sharpe.values()):.2f} .. {max(train_sharpe.values()):.2f}) =====")
        print(pd.DataFrame(s).T.round(2).to_string())
        print(f"VERDICT: {'PASS' if ok else 'FAIL'}")
        all_test = {k: summary(parts(p_)[2])["sharpe"] for k, (_, p_) in runs.items()}
        print(f"(for reference only, test Sharpe of every setting: {min(all_test.values()):.2f} .. {max(all_test.values()):.2f})")
    tr, va, te = parts(ref)
    print("\n===== reference: long SPY open -> close every day =====")
    print(pd.DataFrame({"train": summary(tr), "val": summary(va), "test": summary(te)}).T.round(2).to_string())
    print("\nSUMMARY: " + ", ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in report.items()))


if __name__ == "__main__":
    main()
