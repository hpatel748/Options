"""Direction signal for SPY: will it be higher or lower after `h` bars? (calls vs puts)

    python -m optml.signal --freq 1d     # daily bars since 1993, horizons 1 and 5 days
    python -m optml.signal --freq 1m     # 1-minute bars (Yahoo: last ~30 days), horizons 5/15/30 min

Split strictly by time, by whole days, with a gap of `h` bars so no label crosses into the next part:
    train  = oldest 60%      fit the models
    val    = next 20%        choose the model and the confidence threshold
    test   = newest 20%      scored once, never used for any choice

PASS rule (fixed before any result was seen), judged on the TEST part, all signals:
    1. accuracy above every simple rule (always up, always down, last move continues, last move reverses)
    2. accuracy above 50% with p < 0.01 (binomial, non-overlapping samples; 0.01 because 5 horizons are tested)
    3. average return captured by following the signal > COST_BPS (rough round-trip option cost, in stock terms)

Minute bars are cached in data/raw/minute/ and merged on every run, so the history grows.
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import binomtest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import COST_BPS, MINUTE_DIR, TZ

ALPHA = 0.01



def minute_bars(symbol: str) -> pd.DataFrame:
    """Regular-session 1-minute bars: everything Yahoo has (~30 days) merged with the cache."""
    MINUTE_DIR.mkdir(parents=True, exist_ok=True)
    path = MINUTE_DIR / f"{symbol.replace('^', '')}_1m.parquet"
    now, parts = pd.Timestamp.now(), []
    for k in range(5):                                   # Yahoo: 8 days per request, last 30 days
        end, start = now - pd.Timedelta(days=7 * k), now - pd.Timedelta(days=min(7 * k + 7, 29))
        d = yf.Ticker(symbol).history(start=start, end=end, interval="1m", prepost=False)
        if not d.empty:
            parts.append(d[["Open", "High", "Low", "Close", "Volume"]])
    new = pd.concat(parts) if parts else pd.DataFrame()
    if not new.empty:
        new.index = new.index.tz_convert(TZ).tz_localize(None)
    if path.exists():
        new = pd.concat([pd.read_parquet(path), new])
    new = new[~new.index.duplicated(keep="last")].sort_index()
    new = new.between_time("09:30", "15:59")
    new.to_parquet(path)
    return new


def daily_bars(symbol: str) -> pd.DataFrame:
    d = yf.Ticker(symbol).history(period="max", interval="1d", auto_adjust=True)
    d.index = d.index.tz_localize(None).normalize()
    return d[["Open", "High", "Low", "Close", "Volume"]]



def daily_features(spy: pd.DataFrame, vix: pd.DataFrame) -> pd.DataFrame:
    c, lr = spy["Close"], np.log(spy["Close"]).diff()
    f = pd.DataFrame(index=spy.index)
    for n in (1, 2, 5, 10, 20, 60):
        f[f"r{n}"] = np.log(c).diff(n)
    f["vol5"], f["vol20"], f["vol60"] = (lr.rolling(n).std() * np.sqrt(252) for n in (5, 20, 60))
    f["ma50"], f["ma200"] = c / c.rolling(50).mean() - 1, c / c.rolling(200).mean() - 1
    f["gap"] = np.log(spy["Open"] / c.shift())
    f["intraday"] = np.log(c / spy["Open"])
    f["range"] = (spy["High"] - spy["Low"]) / c
    f["close_pos"] = (c - spy["Low"]) / (spy["High"] - spy["Low"]).replace(0, np.nan)
    f["volume_z"] = np.log(spy["Volume"].replace(0, np.nan)).pipe(lambda v: v - v.rolling(20).mean())
    f["dist_high20"] = c / c.rolling(20).max() - 1
    f["dow"] = spy.index.day_of_week
    v = vix["Close"].reindex(spy.index).ffill()
    f["vix"], f["vix_r1"], f["vix_r5"] = v, np.log(v).diff(), np.log(v).diff(5)
    f["vix_vs_vol"] = v / 100 - f["vol20"]
    f["vix_z"] = (v - v.rolling(60).mean()) / v.rolling(60).std()
    f["day"] = spy.index
    f["close"] = c
    return f


def minute_features(bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
    spy = bars["SPY"]
    c, day = spy["Close"], spy.index.normalize()
    g = lambda s: s.groupby(day)                                         # noqa: E731
    lc = np.log(c)
    f = pd.DataFrame(index=spy.index)
    for n in (1, 5, 15, 30, 60):
        f[f"r{n}"] = g(lc).diff(n)                                       # within the day only
    lr = g(lc).diff()
    f["vol30"] = lr.groupby(day).transform(lambda s: s.rolling(30, min_periods=10).std())
    f["since_open"] = lc - g(np.log(spy["Open"])).transform("first")
    prev_close = c.groupby(day).last().shift()
    f["gap"] = np.log(g(spy["Open"]).transform("first") / day.map(prev_close))
    pv = (spy["Close"] * spy["Volume"])
    f["vwap_dist"] = c / (g(pv).cumsum() / g(spy["Volume"]).cumsum().replace(0, np.nan)) - 1
    hi, lo = g(spy["High"]).cummax(), g(spy["Low"]).cummin()
    f["range_pos"] = (c - lo) / (hi - lo).replace(0, np.nan)
    lv = np.log1p(spy["Volume"])
    f["volume_z"] = lv - lv.groupby(day).transform(lambda s: s.rolling(30, min_periods=5).mean())
    f["minute"] = (spy.index.hour - 9) * 60 + spy.index.minute - 30
    for sym in ("QQQ", "IWM", "TLT", "^VIX"):
        if sym not in bars:
            continue
        x = np.log(bars[sym]["Close"].reindex(spy.index).ffill())
        name = sym.strip("^").lower()
        for n in (5, 15):
            f[f"{name}_r{n}"] = x.groupby(day).diff(n)
    if "qqq_r5" in f:
        f["spy_vs_qqq_r15"] = f["r15"] - f["qqq_r15"]
    if "^VIX" in bars:
        f["vix"] = bars["^VIX"]["Close"].reindex(spy.index).ffill()
    f["day"] = day
    f["close"] = c
    return f


def add_target(f: pd.DataFrame, h: int) -> pd.DataFrame:
    """Log return over the next h bars, never crossing into another day for minute bars."""
    f = f.copy()
    nxt = f.groupby("day")["close"].shift(-h) if f["day"].duplicated().any() else f["close"].shift(-h)
    f["fwd"] = np.log(nxt / f["close"])
    return f



def split(f: pd.DataFrame, h: int, intraday: bool):
    days = np.sort(f["day"].unique())
    a, b = days[int(len(days) * 0.6)], days[int(len(days) * 0.8)]
    if intraday:                 # targets never cross days, so whole-day splits need no extra gap
        return f[f["day"] < a], f[(f["day"] >= a) & (f["day"] < b)], f[f["day"] >= b]
    i_a, i_b = np.searchsorted(days, a), np.searchsorted(days, b)
    return (f[f["day"] < days[i_a - h]], f[(f["day"] >= a) & (f["day"] < days[i_b - h])], f[f["day"] >= b])


def models():
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
        "boosted trees": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, max_iter=300,
                                                        min_samples_leaf=200, l2_regularization=1.0,
                                                        random_state=0),
    }


def rules(d: pd.DataFrame, h: int, intraday: bool) -> dict[str, np.ndarray]:
    past = (d[f"r{h}"] if f"r{h}" in d else d["r5"]).fillna(d["r1"]).fillna(0)
    return {"always up": np.ones(len(d)), "always down": -np.ones(len(d)),
            "last move continues": np.sign(past).replace(0, 1).to_numpy(),
            "last move reverses": -np.sign(past).replace(0, 1).to_numpy()}


def stats(sign: np.ndarray, fwd: np.ndarray, step: int) -> dict:
    hit = np.sign(fwd) == sign
    idx = np.arange(0, len(sign), step)                  # non-overlapping samples for the p-value
    k, n = int(hit[idx].sum()), len(idx)
    return {"accuracy_%": hit.mean() * 100, "n": len(sign), "n_independent": n,
            "p_value": binomtest(k, n, 0.5, alternative="greater").pvalue if n else np.nan,
            "captured_bps": float(np.mean(sign * fwd) * 1e4)}


def run(f_all: pd.DataFrame, h: int, intraday: bool, unit: str) -> bool:
    f = add_target(f_all, h)
    feats = [c for c in f.columns if c not in ("day", "close", "fwd")]
    f = f.dropna(subset=["fwd"])
    f = f[f["fwd"] != 0]                                  # unchanged price: neither call nor put wins
    if not intraday:
        f = f.dropna(subset=feats)
    tr, va, te = split(f, h, intraday)
    y = lambda d: (d["fwd"] > 0).astype(int)              # noqa: E731
    print(f"\n========== SPY next {h} {unit} | train {len(tr):,} ({tr['day'].min():%Y-%m-%d}..{tr['day'].max():%Y-%m-%d}) "
          f"| val {len(va):,} | test {len(te):,} ({te['day'].min():%Y-%m-%d}..{te['day'].max():%Y-%m-%d}) ==========")
    print(f"share of 'up' outcomes: train {y(tr).mean():.1%}, val {y(va).mean():.1%}, test {y(te).mean():.1%}")

    # Choose on validation only.
    fitted, val_acc = {}, {}
    for name, m in models().items():
        X = tr[feats].fillna(0) if name == "logistic" else tr[feats]
        m.fit(X, y(tr))
        fitted[name] = m
        Xv = va[feats].fillna(0) if name == "logistic" else va[feats]
        val_acc[name] = ((m.predict_proba(Xv)[:, 1] > 0.5) == y(va)).mean()
    best = max(val_acc, key=val_acc.get)
    m = fitted[best]
    pv = m.predict_proba(va[feats].fillna(0) if best == "logistic" else va[feats])[:, 1]
    thr = np.quantile(np.abs(pv - 0.5), 0.7)              # "confident" = top 30% on validation
    print("validation accuracy: " + ", ".join(f"{k} {v:.1%}" for k, v in val_acc.items()) + f"  -> using {best}")

    # Test, once.
    step = h
    p = m.predict_proba(te[feats].fillna(0) if best == "logistic" else te[feats])[:, 1]
    sign = np.where(p > 0.5, 1, -1)
    fwd = te["fwd"].to_numpy()
    rows = {f"SIGNAL ({best})": stats(sign, fwd, step)}
    conf = np.abs(p - 0.5) >= thr
    rows["signal, confident only"] = stats(sign[conf], fwd[conf], step) if conf.sum() else {}
    rows["always up, same confident bars"] = stats(np.ones(int(conf.sum())), fwd[conf], step) if conf.sum() else {}
    for name, s in rules(te, h, intraday).items():
        rows[name] = stats(s, fwd, step)
    out = pd.DataFrame(rows).T
    print(out.round({"accuracy_%": 1, "p_value": 4, "captured_bps": 2}).to_string())

    sig, base = rows[f"SIGNAL ({best})"], [rows[k]["accuracy_%"] for k in rules(te, h, intraday)]
    checks = {"beats every simple rule": sig["accuracy_%"] > max(base),
              f"above 50% with p < {ALPHA}": sig["p_value"] < ALPHA,
              f"captures > {COST_BPS} bp cost": sig["captured_bps"] > COST_BPS}
    ok = all(checks.values())
    print(" | ".join(f"{k}: {'yes' if v else 'NO'}" for k, v in checks.items()))
    print(f"VERDICT: {'PASS' if ok else 'FAIL'}")
    return ok


def main() -> None:
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--freq", choices=["1d", "1m"], default="1d")
    p.add_argument("--horizons", type=int, nargs="+")
    args = p.parse_args()
    if args.freq == "1d":
        f = daily_features(daily_bars("SPY"), daily_bars("^VIX"))
        hs, unit, intraday = args.horizons or [1, 5], "day(s)", False
    else:
        bars = {s: minute_bars(s) for s in ("SPY", "QQQ", "IWM", "TLT", "^VIX")}
        print(f"minute bars: {len(bars['SPY']):,} for SPY over {bars['SPY'].index.normalize().nunique()} days "
              f"({bars['SPY'].index.min():%Y-%m-%d} .. {bars['SPY'].index.max():%Y-%m-%d %H:%M})")
        f = minute_features(bars)
        hs, unit, intraday = args.horizons or [5, 15, 30], "minutes", True
    for h in hs:
        run(f, h, intraday, unit)


if __name__ == "__main__":
    main()
