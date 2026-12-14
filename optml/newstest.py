"""Does headline sentiment (FinBERT, -1/0/+1) predict SPY? Alpaca news from 2026-04-29.

    python -m optml.news download && python -m optml.news score
    python -m optml.newstest

Everything below was fixed BEFORE any result was seen.

HOURLY: at 10:00, 11:00, ..., 15:00 ET the feature is the mean FinBERT score (P(pos) - P(neg)) of every
  headline created in the previous 60 minutes, as a z-score against the same hours of the previous
  5 trading days (FinBERT has its own lean; only past data). Trade SPY from that minute's open to the
  open 60 minutes later.
OVERNIGHT: headlines from 16:00 the day before to 09:30 -> trade SPY 09:31 open -> close.

Signal: +1 if z > k, -1 if z < -k, 0 = no trade (k chosen on train from 0, 0.5, 1), OR a logistic model
on (z, mean score, headline count, share positive, share negative); the one with the better validation
accuracy is used. Split by date: train to 2026-08-31 | val to 2026-10-15 | test after (scored once).

PASS (as in signal.py): test accuracy above every simple rule (always up, always down, last hour
continues, last hour reverses), above 50% with p < 0.01, and average captured move > 1.5 bp.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .alpaca import load as load_minutes
from .config import COST_BPS, PROCESSED_DIR

ALPHA = 0.01
TRAIN_END, VAL_END = "2026-08-31", "2026-10-15"


def build(news: pd.DataFrame, bars: pd.DataFrame) -> dict[str, pd.DataFrame]:
    days = bars.index.normalize().unique()
    days = days[days >= news["time"].min().normalize() + pd.Timedelta(days=1)]
    t = news["time"].to_numpy()
    cum = {k: np.concatenate([[0], np.cumsum(v)]) for k, v in
           {"score": news["score"].to_numpy(), "n": np.ones(len(news)), "pos": (news["label"] == 1).to_numpy(float),
            "neg": (news["label"] == -1).to_numpy(float)}.items()}

    def window(a, b):
        i, j = np.searchsorted(t, np.datetime64(a)), np.searchsorted(t, np.datetime64(b))
        n = j - i
        return {"n": n, "mean": (cum["score"][j] - cum["score"][i]) / n if n else np.nan,
                "pos": (cum["pos"][j] - cum["pos"][i]) / n if n else np.nan,
                "neg": (cum["neg"][j] - cum["neg"][i]) / n if n else np.nan}

    hourly, overnight = [], []
    opens = bars["Open"]
    for k, d in enumerate(days):
        prev = days[k - 1] if k else d - pd.Timedelta(days=1)
        o = window(prev + pd.Timedelta(hours=16), d + pd.Timedelta(hours=9, minutes=30))
        a, b = d + pd.Timedelta(hours=9, minutes=31), d + pd.Timedelta(hours=15, minutes=59)
        if a in opens.index and b in bars.index:
            overnight.append({"day": d, "ts": d, **o, "fwd": np.log(bars.loc[b, "Close"] / opens[a]),
                              "past": np.log(opens[a] / bars.loc[prev + pd.Timedelta(hours=15, minutes=59), "Close"])
                              if prev + pd.Timedelta(hours=15, minutes=59) in bars.index else np.nan})
        for h in range(10, 16):
            ts = d + pd.Timedelta(hours=h)
            nxt = ts + pd.Timedelta(hours=1) if h < 15 else d + pd.Timedelta(hours=15, minutes=59)
            if ts not in opens.index or nxt not in bars.index:
                continue
            end_px = opens[nxt] if h < 15 else bars.loc[nxt, "Close"]
            back = ts - pd.Timedelta(hours=1)
            hourly.append({"day": d, "ts": ts, "hour": h, **window(back, ts),
                           "fwd": np.log(end_px / opens[ts]),
                           "past": np.log(opens[ts] / opens[back]) if back in opens.index else np.nan})
    out = {}
    for name, df in [("hourly", pd.DataFrame(hourly)), ("overnight", pd.DataFrame(overnight))]:
        key = "hour" if name == "hourly" else None
        g = df.groupby(key)["mean"] if key else df["mean"]
        roll = lambda s: s.shift(1).rolling(5, min_periods=3)                       # noqa: E731
        mu = g.transform(lambda s: roll(s).mean()) if key else roll(df["mean"]).mean()
        sd = g.transform(lambda s: roll(s).std()) if key else roll(df["mean"]).std()
        df["z"] = (df["mean"] - mu) / sd
        out[name] = df.dropna(subset=["z", "fwd"]).query("fwd != 0").reset_index(drop=True)
    return out


def stats(sign, fwd) -> dict:
    sign, fwd = np.asarray(sign), np.asarray(fwd)
    m = sign != 0
    hit = np.sign(fwd[m]) == sign[m]
    n = int(m.sum())
    return {"trades": n, "accuracy_%": hit.mean() * 100 if n else np.nan,
            "p_value": binomtest(int(hit.sum()), n, 0.5, alternative="greater").pvalue if n else np.nan,
            "captured_bp": float(np.mean(sign[m] * fwd[m]) * 1e4) if n else np.nan}


def run(name: str, df: pd.DataFrame) -> None:
    tr, va, te = df[df["day"] <= TRAIN_END], df[(df["day"] > TRAIN_END) & (df["day"] <= VAL_END)], df[df["day"] > VAL_END]
    print(f"\n========== {name.upper()} | train {len(tr)} ({tr['day'].min():%m-%d}..{tr['day'].max():%m-%d}) "
          f"| val {len(va)} | test {len(te)} ({te['day'].min():%m-%d}..{te['day'].max():%m-%d}) "
          f"| headlines per window: median {df['n'].median():.0f} ==========")
    acc = lambda s, d: (np.sign(d["fwd"]) == s)[s != 0].mean()                     # noqa: E731
    rule = lambda d, k: np.select([d["z"] > k, d["z"] < -k], [1, -1], 0)            # noqa: E731
    k = max((0, 0.5, 1), key=lambda k: acc(rule(tr, k), tr))
    feats = ["z", "mean", "n", "pos", "neg"]
    lg = make_pipeline(StandardScaler(), LogisticRegression(C=0.1)).fit(tr[feats], (tr["fwd"] > 0).astype(int))
    model = lambda d: np.where(lg.predict_proba(d[feats])[:, 1] > 0.5, 1, -1)      # noqa: E731
    v_rule, v_lg = acc(rule(va, k), va), acc(model(va), va)
    use_rule = v_rule >= v_lg
    print(f"validation accuracy: rule (k={k}) {v_rule:.1%}, logistic {v_lg:.1%} -> using "
          f"{'rule' if use_rule else 'logistic'}")
    sig = rule(te, k) if use_rule else model(te)
    past = np.sign(te["past"].fillna(0)).replace(0, 1).to_numpy()
    rows = {"SIGNAL": stats(sig, te["fwd"]), "always up": stats(np.ones(len(te)), te["fwd"]),
            "always down": stats(-np.ones(len(te)), te["fwd"]), "last move continues": stats(past, te["fwd"]),
            "last move reverses": stats(-past, te["fwd"])}
    print(pd.DataFrame(rows).T.round({"accuracy_%": 1, "p_value": 4, "captured_bp": 2}).to_string())
    s = rows["SIGNAL"]
    checks = {"beats every simple rule": s["accuracy_%"] > max(r["accuracy_%"] for k_, r in rows.items() if k_ != "SIGNAL"),
              f"p < {ALPHA}": s["p_value"] < ALPHA, f"> {COST_BPS} bp": s["captured_bp"] > COST_BPS}
    print(" | ".join(f"{k_}: {'yes' if v else 'NO'}" for k_, v in checks.items()))
    print(f"VERDICT: {'PASS' if all(checks.values()) else 'FAIL'}")
    q = pd.qcut(df["z"], 5, labels=False)
    print("context, all periods: SPY move (bp) by news-sentiment fifth, most negative -> most positive: "
          + str((df["fwd"] * 1e4).groupby(q).mean().round(1).tolist()))


def main() -> None:
    warnings.filterwarnings("ignore")
    news = pd.read_parquet(PROCESSED_DIR / "news_scored.parquet").sort_values("time")
    bars = load_minutes("SPY")
    sets = build(news, bars)
    for name, df in sets.items():
        run(name, df)


if __name__ == "__main__":
    main()
