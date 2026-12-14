"""Do scheduled events give a tradable signal? Fed meetings and earnings surprises.

    python -m optml.events fed
    python -m optml.events earnings

Everything below was fixed BEFORE any result was seen.

FED (SPY 1-minute bars from Alpaca, scheduled FOMC statements 2016 on, released 14:00 ET):
  a. pre-FOMC drift: long SPY from 14:00 the trading day before to 14:00 on the day; compared with
     the same 24-hour window on all other days.
  b. decision -1/0/+1: cut -> long, hike -> short, hold -> no trade.
  c. statement tone -1/0/+1: FinBERT score of every sentence, averaged; more positive than the
     previous statement -> long, more negative -> short.
  Entry for b and c at 14:05 (after the statement is out), exit at 15:59 the same day or at the
  next day's close. Cost 1.5 bp per trade. Split: train 2016-2021 | val 2022-2023 | test 2024-now.

EARNINGS (Yahoo surprise %, 50 large US stocks, 2005 on):
  signal +1 if surprise > s, -1 if < -s (s chosen on train from 0, 2, 5, 10%).
  Enter at the close of the reaction day (the day the price can react), hold 1, 5 or 20 trading
  days, return measured against SPY (market move removed). Cost 10 bp per trade.
  Split: train 2005-2016 | val 2017-2020 | test 2021-now.

PASS (each test): test mean return after costs > 0 with t > 2.5, AND validation mean > 0.
"""
from __future__ import annotations

import argparse
import re
import warnings

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from .alpaca import load as load_minutes
from .config import PROCESSED_DIR, RAW_DIR, TZ
from .cli import run

T_PASS = 2.5
UA = {"User-Agent": "Mozilla/5.0 (research script)"}
FED = "https://www.federalreserve.gov"
EVENT_DIR = RAW_DIR / "events"


def stats(x, cost_bp) -> dict:
    x = np.asarray(x, float) - cost_bp
    x = x[~np.isnan(x)]
    if len(x) < 3:
        return {"n": len(x)}
    return {"n": len(x), "mean_bp": x.mean(), "median_bp": np.median(x), "win_%": (x > 0).mean() * 100,
            "t": x.mean() / x.std(ddof=1) * np.sqrt(len(x))}


def verdict(rows: dict) -> str:
    te, va = rows.get("test", {}), rows.get("val", {})
    ok = te.get("t", 0) > T_PASS and te.get("mean_bp", 0) > 0 and va.get("mean_bp", -1) > 0
    return "PASS" if ok else "FAIL"



def fomc_statements() -> pd.DataFrame:
    EVENT_DIR.mkdir(parents=True, exist_ok=True)
    path = EVENT_DIR / "fomc.parquet"
    if path.exists():
        old = pd.read_parquet(path)
        if old["date"].max() >= pd.Timestamp.now().normalize() - pd.Timedelta(days=45):
            return old
    pages = [f"{FED}/monetarypolicy/fomchistorical{y}.htm" for y in range(2016, 2021)]
    pages.append(f"{FED}/monetarypolicy/fomccalendars.htm")
    dates = set()
    for u in pages:
        dates |= set(re.findall(r"monetary(\d{8})a\.htm", requests.get(u, headers=UA, timeout=60).text))
    rows = []
    for d in sorted(dates):
        if not ("20160101" <= d <= pd.Timestamp.now().strftime("%Y%m%d")):
            continue
        html = requests.get(f"{FED}/newsevents/pressreleases/monetary{d}a.htm", headers=UA,
                            timeout=60).content.decode("utf-8", "replace").replace("\u202f", " ")
        text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).replace("&#x27;", "'").replace("&amp;", "&")
        m = re.search(r"For release at (\d{1,2}:\d{2} [ap]\.m\.)", text)
        start = m.end() if m else 0
        end = text.find("Voting for", start)
        body = text[start:end if end > 0 else start + 4000].replace("-->", " ")
        body = re.sub(r"^.*?Share\s+", "", body[:400]) + body[400:] if "Share" in body[:400] else body
        dec = re.search(r"(raise|lower|maintain|reduce|increase|decrease)\w* the target range", body)
        word = dec.group(1) if dec else ""
        decision = 1 if word in ("lower", "reduce", "decrease") else -1 if word in ("raise", "increase") else 0
        rows.append({"date": pd.Timestamp(d), "release": m.group(1) if m else "", "decision": decision,
                     "decision_word": word, "text": body.strip()})
    df = pd.DataFrame(rows)
    df.to_parquet(path, index=False)
    return df


def statement_tone(df: pd.DataFrame) -> pd.Series:
    from .news import finbert
    sents, owner = [], []
    for i, t in enumerate(df["text"]):
        for s in re.split(r"(?<=[.;])\s+", t):
            if len(s.split()) >= 5:
                sents.append(s)
                owner.append(i)
    p = finbert(sents, batch=128)
    sc = pd.Series(p[:, 0] - p[:, 2]).groupby(owner).mean()
    return sc.reindex(range(len(df))).to_numpy()


def price_at(bars: pd.DataFrame, ts: pd.Timestamp, field: str = "Open") -> float:
    """First bar at or after ts on the same day."""
    day = bars.loc[ts.normalize(): ts.normalize() + pd.Timedelta(hours=23)]
    after = day[day.index >= ts]
    return float(after[field].iloc[0]) if len(after) else np.nan


def fed() -> None:
    st = fomc_statements()
    st = st[st["release"].isin(["2:00 p.m.", "2:00 p.m"])].reset_index(drop=True)   # scheduled statements
    st["tone"] = statement_tone(st)
    st["tone_change"] = st["tone"].diff()
    bars = load_minutes("SPY")
    days = bars.index.normalize().unique()
    close = bars.groupby(bars.index.normalize())["Close"].last()
    at14 = bars[bars.index.time == pd.Timestamp("13:59").time()]["Close"]
    at14.index = at14.index.normalize()

    pre_all = np.log(at14 / at14.shift()).dropna() * 1e4             # 14:00 previous day -> 14:00
    rows = []
    for _, r in st.iterrows():
        d = r["date"]
        if d not in days:
            continue
        nxt = days[days > d]
        entry = price_at(bars, d + pd.Timedelta(hours=14, minutes=5))
        out = {"date": d, "decision": r["decision"], "tone": r["tone"], "tone_change": r["tone_change"],
               "pre_drift": pre_all.get(d, np.nan),
               "to_close": np.log(close[d] / entry) * 1e4,
               "to_next_close": np.log(close[nxt[0]] / entry) * 1e4 if len(nxt) else np.nan}
        rows.append(out)
    ev = pd.DataFrame(rows)
    ev.to_csv(PROCESSED_DIR / "fomc_events.csv", index=False)
    period = lambda d: "train" if d <= pd.Timestamp("2021-12-31") else "val" if d <= pd.Timestamp("2023-12-31") else "test"  # noqa: E731
    ev["period"] = ev["date"].map(period)
    print(f"FOMC scheduled statements with SPY minute data: {len(ev)} "
          f"({ev['date'].min():%Y-%m-%d} .. {ev['date'].max():%Y-%m-%d}); decisions "
          f"{ev['decision'].map({1: 'cut', -1: 'hike', 0: 'hold'}).value_counts().to_dict()}")

    # a. pre-FOMC drift vs every other day
    non = pre_all[~pre_all.index.isin(ev["date"])]
    res = {p: stats(g["pre_drift"], 1.5) for p, g in ev.groupby("period")}
    print("\n=== a. PRE-FOMC DRIFT: long SPY 14:00 day before -> 14:00 announcement day (bp, after 1.5 bp cost) ===")
    print(pd.DataFrame(res).T.reindex(["train", "val", "test"]).round(2).to_string())
    print("same window, all other days: " + ", ".join(
        f"{p} {non[non.index.map(period) == p].mean():+.1f} bp" for p in ("train", "val", "test")))
    print(f"VERDICT: {verdict(res)}")

    for name, col in [("b. DECISION (cut = long, hike = short)", "decision"),
                      ("c. STATEMENT TONE CHANGE (FinBERT; more positive = long)", "tone_change")]:
        print(f"\n=== {name} ===")
        sig = np.sign(ev[col]).fillna(0)
        for win in ("to_close", "to_next_close"):
            x = (sig * ev[win]).where(sig != 0)
            res = {p: stats(x[ev["period"] == p], 1.5) for p in ("train", "val", "test")}
            print(f"-- 14:05 -> {'close' if win == 'to_close' else 'next day close'} --")
            print(pd.DataFrame(res).T.round(2).to_string())
            print(f"VERDICT: {verdict(res)}")
    print("\nTone by statement (most negative / most positive):")
    print(ev.sort_values("tone")[["date", "decision", "tone", "to_close"]].iloc[[0, 1, 2, -3, -2, -1]].round(3).to_string(index=False))



UNIVERSE = ("AAPL MSFT NVDA AMZN META GOOGL TSLA AVGO JPM V MA UNH XOM JNJ PG HD COST WMT BAC KO PEP ABBV MRK "
            "CVX ADBE CRM NFLX AMD INTC CSCO ORCL QCOM TXN IBM DIS MCD NKE BA CAT GE GS MS WFC C T VZ PFE TMO "
            "LLY HON").split()


def earnings_events() -> pd.DataFrame:
    EVENT_DIR.mkdir(parents=True, exist_ok=True)
    path = EVENT_DIR / "earnings.parquet"
    if path.exists() and (pd.Timestamp.now() - pd.Timestamp(path.stat().st_mtime, unit="s")).days < 7:
        return pd.read_parquet(path)
    rows = []
    for t in UNIVERSE:
        try:
            e = yf.Ticker(t).get_earnings_dates(limit=100)
        except Exception as ex:                          # noqa: BLE001
            print(f"  {t}: {ex}")
            continue
        e = e.dropna(subset=["Surprise(%)"])
        for ts, r in e.iterrows():
            ts = pd.Timestamp(ts)
            local = ts.tz_convert(TZ).tz_localize(None) if ts.tzinfo else ts
            rows.append({"ticker": t, "time": local, "surprise": r["Surprise(%)"],
                         "estimate": r["EPS Estimate"], "reported": r["Reported EPS"]})
    df = pd.DataFrame(rows)
    df.to_parquet(path, index=False)
    return df


def earnings() -> None:
    ev = earnings_events()
    ev = ev[ev["time"] >= "2005-01-01"]
    px = yf.download(UNIVERSE + ["SPY"], start="2004-06-01", auto_adjust=True, progress=False)["Close"]
    px.index = px.index.tz_localize(None).normalize() if px.index.tz else px.index.normalize()
    lr = np.log(px).diff()
    cal = px.index
    out = []
    for _, r in ev.iterrows():
        if r["ticker"] not in px:
            continue
        d = r["time"].normalize()
        # Report after noon (usually after the close) -> the next trading day reacts.
        k = np.searchsorted(cal, d, side="right" if r["time"].hour >= 12 else "left")
        if k >= len(cal) - 1:
            continue
        rec = {"ticker": r["ticker"], "react": cal[k], "surprise": r["surprise"],
               "reaction_day_bp": (lr[r["ticker"]].iloc[k] - lr["SPY"].iloc[k]) * 1e4}
        for h in (1, 5, 20):
            if k + h < len(cal):
                rec[f"h{h}"] = ((lr[r["ticker"]].iloc[k + 1:k + h + 1] - lr["SPY"].iloc[k + 1:k + h + 1]).sum()) * 1e4
        out.append(rec)
    e = pd.DataFrame(out).dropna(subset=["reaction_day_bp"])
    period = lambda d: "train" if d <= pd.Timestamp("2016-12-31") else "val" if d <= pd.Timestamp("2020-12-31") else "test"  # noqa: E731
    e["period"] = e["react"].map(period)
    e.to_csv(PROCESSED_DIR / "earnings_events.csv", index=False)
    print(f"earnings events: {len(e):,} for {e['ticker'].nunique()} stocks, "
          f"{e['react'].min():%Y-%m-%d} .. {e['react'].max():%Y-%m-%d}; per period {e['period'].value_counts().to_dict()}")
    same = np.sign(e["surprise"]) == np.sign(e["reaction_day_bp"])
    print(f"(context, not tradable: on the reaction day itself the stock moved the surprise's way "
          f"{same.mean():.0%} of the time)")

    for h in (1, 5, 20):
        col = f"h{h}"
        best, best_t = None, -np.inf
        for s in (0, 2, 5, 10):
            sig = np.select([e["surprise"] > s, e["surprise"] < -s], [1, -1], 0)
            x = pd.Series(sig * e[col], index=e.index).where(sig != 0)
            st = stats(x[e["period"] == "train"], 10)
            if st.get("t", -np.inf) > best_t:
                best, best_t = s, st["t"]
        sig = np.select([e["surprise"] > best, e["surprise"] < -best], [1, -1], 0)
        x = pd.Series(sig * e[col], index=e.index).where(sig != 0)
        res = {p: stats(x[e["period"] == p], 10) for p in ("train", "val", "test")}
        longs = pd.Series(np.where(sig == 1, e[col], np.nan))
        shorts = pd.Series(np.where(sig == -1, -e[col], np.nan))
        print(f"\n=== EARNINGS SURPRISE, hold {h} day(s) after the reaction day "
              f"(threshold chosen on train: {best}%), vs SPY, after 10 bp cost ===")
        print(pd.DataFrame(res).T.round(2).to_string())
        print("test, beats alone: " + str({k: round(v, 2) for k, v in stats(longs[e['period'] == 'test'], 10).items()})
              + " | misses alone: " + str({k: round(v, 2) for k, v in stats(shorts[e['period'] == 'test'], 10).items()}))
        print(f"VERDICT: {verdict(res)}")


def main() -> None:
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["fed", "earnings"])
    a = p.parse_args()
    fed() if a.cmd == "fed" else earnings()


if __name__ == "__main__":
    run(main)
