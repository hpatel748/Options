"""Backtest selling SPY volatility: short strangles and iron condors, one new position a week.

    python -m optml.volsell

Everything below was fixed BEFORE any result was seen.

Data: DoltHub SPY end-of-day chains, 2019-02 on (weekly in 2019, Mon/Wed/Fri 2020 to mid-Sept 2024,
daily after). Weekend-dated snapshots count as the Friday before. Days with stale quotes (put-call
parity off by more than 1%) are skipped for entries and exits.

Entry: the first usable snapshot of each week; the expiration with 25-70 days left closest to 35.
  strangle: sell the put and the call with |delta| closest to D (D = 0.16 or 0.30)
  condor:   the same, plus buy the put and call with |delta| closest to 0.05 beyond them (capped loss)
Prices: sell at the bid, buy at the ask, $0.65 commission per contract per leg each way.
Exits, checked only on snapshot days (so a stop can be blown through, as in a real crash):
  profit take P (50% of the credit, or none) | stop L (loss of 2x the credit, or none)
  | time T (close with <= 21 days left, or hold to expiry and settle at the SPY close)
Legs without a quote on a check day are priced from that day's other quotes (surface.py), less half
the leg's entry spread; if that is impossible the day is skipped.

Capital per position: condor = its maximum loss; strangle = 20% of SPY's notional (roughly the broker
margin for an uncovered strangle). Return per trade = P&L / capital.

Split by entry date: train 2019-2021 (chooses the settings) | val 2022-2023 | test 2024-now (scored once).
PASS (per structure, train-chosen settings): test mean return per trade > 0 with HAC t > 2.3
(2 structures tested) AND validation total > 0.
"""
from __future__ import annotations

import glob
import itertools
import os

import numpy as np
import pandas as pd
import yfinance as yf

from .build import drop_stale_days
from .config import CHAIN_DIR, COMMISSION, DATA_DIR, UNDERLYING_DIR
from .stats import hac_t
from .surface import estimate_mid, smiles

TRAIN_END, VAL_END = "2021-12-31", "2023-12-31"
T_PASS = 2.3
LEGS = ["sp", "sc", "lp", "lc"]          # short put, short call, long put, long call



def spy_daily() -> pd.DataFrame:
    path = UNDERLYING_DIR / "SPY_long.parquet"
    if path.exists() and pd.read_parquet(path)["date"].max() >= pd.Timestamp.now().normalize() - pd.Timedelta(days=4):
        return pd.read_parquet(path)
    s = yf.Ticker("SPY").history(start="2018-06-01", auto_adjust=False)["Close"]
    r = yf.Ticker("^IRX").history(start="2018-06-01")["Close"] / 100
    s.index, r.index = s.index.tz_localize(None).normalize(), r.index.tz_localize(None).normalize()
    df = pd.DataFrame({"spot": s, "rate": r.reindex(s.index).ffill()}).rename_axis("date").reset_index()
    df.to_parquet(path, index=False)
    return df


def chains() -> pd.DataFrame:
    frames = []
    for f in sorted(glob.glob(str(CHAIN_DIR / "SPY" / "*.csv.gz"))):
        if os.path.getsize(f) < 200:
            continue
        x = pd.read_csv(f)
        if not x.empty:
            frames.append(x)
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    wd = df["date"].dt.dayofweek
    df.loc[wd == 5, "date"] -= pd.Timedelta(days=1)      # Saturday snapshot = Friday close
    df.loc[wd == 6, "date"] -= pd.Timedelta(days=2)
    df["expiration"] = pd.to_datetime(df["expiration"])
    df["is_call"] = (df["call_put"] == "Call").astype("int8")
    df = df.rename(columns={"act_symbol": "ticker", "vol": "iv"})
    df = df[(df["ask"] > 0) & (df["ask"] >= df["bid"]) & (df["bid"] >= 0) & (df["expiration"] > df["date"])]
    df = df.drop_duplicates(["date", "expiration", "strike", "is_call"])
    df["mid"] = (df["bid"] + df["ask"]) / 2
    df["dte"] = (df["expiration"] - df["date"]).dt.days
    u = spy_daily()
    df = df.merge(u, on="date", how="inner")
    return drop_stale_days(df)



def open_position(day: pd.DataFrame, structure: str, D: float):
    exp = day[day["dte"].between(25, 70)]
    if exp.empty:
        return None
    e = exp.loc[(exp["dte"] - 35).abs().idxmin(), "expiration"]
    c = day[(day["expiration"] == e) & day["delta"].notna()]
    puts, calls = c[c["is_call"] == 0], c[c["is_call"] == 1]
    puts, calls = puts[puts["bid"] > 0], calls[calls["bid"] > 0]
    if puts.empty or calls.empty:
        return None
    sp = puts.loc[(puts["delta"] + D).abs().idxmin()]
    sc = calls.loc[(calls["delta"] - D).abs().idxmin()]
    if sp["strike"] >= sc["strike"]:
        return None
    legs = {"sp": sp, "sc": sc}
    if structure == "condor":
        lp = c[(c["is_call"] == 0) & (c["strike"] < sp["strike"])]
        lc = c[(c["is_call"] == 1) & (c["strike"] > sc["strike"])]
        if lp.empty or lc.empty:
            return None
        legs["lp"] = lp.loc[(lp["delta"] + 0.05).abs().idxmin()]
        legs["lc"] = lc.loc[(lc["delta"] - 0.05).abs().idxmin()]
    credit = sp["bid"] + sc["bid"] - sum(legs[k]["ask"] for k in ("lp", "lc") if k in legs)
    fees = COMMISSION * len(legs) / 100                       # per share
    spot = day["spot"].iloc[0]
    if structure == "condor":
        width = max(sp["strike"] - legs["lp"]["strike"], legs["lc"]["strike"] - sc["strike"])
        capital = (width - credit + fees) * 100
    else:
        capital = 0.20 * spot * 100
    if credit <= fees or capital <= 0:
        return None
    return {"exp": e, "legs": legs, "credit": credit - fees, "capital": capital, "spot": spot,
            "half": {k: (v["ask"] - v["bid"]) / 2 / max(v["mid"], 0.01) for k, v in legs.items()}}


def close_cost(pos, day: pd.DataFrame, sm) -> float | None:
    """Cost per share to close everything on this snapshot (shorts at the ask, longs at the bid), fees included."""
    q = day[day["expiration"] == pos["exp"]].set_index(["strike", "is_call"])
    total = 0.0
    for k, leg in pos["legs"].items():
        key = (leg["strike"], leg["is_call"])
        short = k.startswith("s")
        if key in q.index:
            r = q.loc[key]
            r = r.iloc[0] if isinstance(r, pd.DataFrame) else r
            px = r["ask"] if short else r["bid"]
        else:
            row = pd.DataFrame([{"ticker": "SPY", "d": day["date"].iloc[0], "is_call": leg["is_call"],
                                 "expiration": pos["exp"], "strike": leg["strike"]}])
            est = estimate_mid(row, sm, "d")[0][0]
            if np.isnan(est):
                return None
            px = est * (1 + pos["half"][k]) if short else est * (1 - pos["half"][k])
        total += px if short else -px
    return total + COMMISSION * len(pos["legs"]) / 100


def settle(pos, spot: float) -> float:
    v = 0.0
    for k, leg in pos["legs"].items():
        intr = max(spot - leg["strike"], 0) if leg["is_call"] else max(leg["strike"] - spot, 0)
        v += intr if k.startswith("s") else -intr
    return v


def run(df: pd.DataFrame, by_day: dict, sm, spot: pd.Series, structure: str, D: float, P, L, T) -> pd.DataFrame:
    dates = sorted(by_day)
    weeks = pd.Series(dates).groupby(pd.Series(dates).dt.to_period("W")).first()
    rows = []
    for entry in weeks:
        pos = open_position(by_day[entry], structure, D)
        if pos is None:
            continue
        exit_date, pnl, why = None, None, None
        for d in dates[dates.index(entry) + 1:]:
            if d >= pos["exp"]:
                break
            dte = (pos["exp"] - d).days
            cost = close_cost(pos, by_day[d], sm)
            if cost is None:
                continue
            gain = pos["credit"] - cost
            if P is not None and gain >= P * pos["credit"]:
                exit_date, pnl, why = d, gain, "profit"
            elif L is not None and -gain >= L * pos["credit"]:
                exit_date, pnl, why = d, gain, "stop"
            elif T and dte <= T:
                exit_date, pnl, why = d, gain, "time"
            if exit_date is not None:
                break
        if exit_date is None:
            s = spot[spot.index <= pos["exp"]]
            if s.index.max() < pos["exp"] - pd.Timedelta(days=4) or pos["exp"] > spot.index.max():
                continue                                  # not finished yet
            exit_date, pnl, why = pos["exp"], pos["credit"] - settle(pos, s.iloc[-1]), "expiry"
        rows.append({"entry": entry, "exit": exit_date, "why": why, "spot": pos["spot"],
                     "sp": pos["legs"]["sp"]["strike"], "sc": pos["legs"]["sc"]["strike"],
                     "credit_$": pos["credit"] * 100, "pnl_$": pnl * 100, "capital_$": pos["capital"],
                     "ret_%": pnl * 100 / pos["capital"] * 100})
    return pd.DataFrame(rows)



def summary(t: pd.DataFrame, alloc: float = 0.10) -> dict:
    """Per-trade stats, plus an account that puts `alloc` of its value into each new weekly position."""
    if t.empty:
        return {}
    r = t["ret_%"].to_numpy() / 100
    acct = (t.assign(x=alloc * t["ret_%"] / 100).groupby("exit")["x"].sum().sort_index())
    eq = (1 + acct).cumprod()
    years = max((t["exit"].max() - t["entry"].min()).days / 365.25, 0.25)
    return {"trades": len(t), "win_%": (r > 0).mean() * 100, "avg_win_%": r[r > 0].mean() * 100 if (r > 0).any() else np.nan,
            "avg_loss_%": r[r <= 0].mean() * 100 if (r <= 0).any() else np.nan, "worst_%": r.min() * 100,
            "per_trade_%": r.mean() * 100, "t": hac_t(r, 5, min_n=10),
            "acct_per_year_%": (eq.iloc[-1] ** (1 / years) - 1) * 100,
            "acct_max_dd_%": ((eq / eq.cummax()) - 1).min() * 100}


def parts(t):
    return (t[t["entry"] <= TRAIN_END], t[(t["entry"] > TRAIN_END) & (t["entry"] <= VAL_END)], t[t["entry"] > VAL_END])


def main() -> None:
    df = chains()
    u = spy_daily().set_index("date")["spot"]
    by_day = {d: g for d, g in df.groupby("date")}
    sm = smiles(df)
    print(f"SPY chains: {len(by_day)} usable snapshot days, {min(by_day):%Y-%m-%d} .. {max(by_day):%Y-%m-%d}")
    print("snapshots per year: " + ", ".join(f"{y}: {n}" for y, n in pd.Series(list(by_day)).dt.year.value_counts().sort_index().items()))

    grid = list(itertools.product([0.16, 0.30], [0.5, None], [2.0, None], [21, 0]))
    out_dir = DATA_DIR
    verdicts = {}
    for structure in ("strangle", "condor"):
        runs = {}
        for D, P, L, T in grid:
            runs[(D, P, L, T)] = run(df, by_day, sm, u, structure, D, P, L, T)
        def tr_score(k):
            s = summary(parts(runs[k])[0])
            return s.get("per_trade_%", np.nan) / (runs[k]["ret_%"].std() or np.nan) if s else -np.inf
        scores = {k: tr_score(k) for k in runs}
        best = max(scores, key=lambda k: -np.inf if np.isnan(scores[k]) else scores[k])
        t = runs[best]
        t.to_csv(out_dir / f"volsell_{structure}.csv", index=False)
        tr, va, te = parts(t)
        res = pd.DataFrame({"train": summary(tr), "val": summary(va), "test": summary(te)}).T
        ok = (res.loc["test", "per_trade_%"] > 0 and res.loc["test", "t"] > T_PASS and va["ret_%"].sum() > 0)
        verdicts[structure] = ok
        D, P, L, T = best
        print(f"\n===== {structure.upper()}: chosen on train -> short delta {D}, profit take "
              f"{'50%' if P else 'none'}, stop {'2x credit' if L else 'none'}, "
              f"{'close at 21 days left' if T else 'hold to expiry'} =====")
        print(res.round(2).to_string())
        print(f"exits: {t['why'].value_counts().to_dict()}")
        worst = t.nsmallest(5, "ret_%")[["entry", "exit", "why", "spot", "sp", "sc", "credit_$", "pnl_$", "ret_%"]]
        print("worst trades:\n" + worst.round(1).to_string(index=False))
        test_all = {k: summary(parts(v)[2]).get("per_trade_%", np.nan) for k, v in runs.items()}
        print(f"(reference only: test per-trade return over all {len(grid)} settings "
              f"{np.nanmin(list(test_all.values())):.2f}% .. {np.nanmax(list(test_all.values())):.2f}%)")
        print(f"VERDICT {structure}: {'PASS' if ok else 'FAIL'}")

    # Context: SPY itself over each period.
    for name, (a, b) in {"train": ("2019-02-01", TRAIN_END), "val": (TRAIN_END, VAL_END),
                         "test": (VAL_END, str(u.index.max().date()))}.items():
        s = u[(u.index > a) & (u.index <= b)]
        yrs = (s.index[-1] - s.index[0]).days / 365.25
        dd = (s / s.cummax() - 1).min() * 100
        print(f"SPY itself, {name}: {((s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1) * 100:+.1f}% a year "
              f"(price only), worst drawdown {dd:.1f}%")
    print("\nSUMMARY: " + ", ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in verdicts.items()))


if __name__ == "__main__":
    main()
