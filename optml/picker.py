"""Option picker: which option to BUY today, with a strict walk-forward backtest.

    python -m optml.picker backtest                 # walk-forward test for H = 1, 5, 10 days
    python -m optml.picker backtest --hold 5
    python -m optml.picker pick --hold 5            # today's picks (only if the backtest passed)

Label: the return from buying at today's ASK and selling H trading days later at the BID
    ret = exit_bid / ask - 1
exit_bid is the real bid when the contract is quoted on the exit day; otherwise the
exit mid is estimated from that day's other quotes (surface.py) and haircut by the
contract's own half-spread. Results on real-quote exits are reported separately.

Walk-forward: every month a fresh ensemble is trained only on trades whose EXIT
date is before that month starts (no overlap with the future), then picks options
for every day of that month. Each pick is made by a model that never saw its outcome.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
from torch import nn

from .build import KEY
from .config import MODEL_DIR, PROCESSED_DIR, TICKERS, UNDERLYING_DIR
from .features import FEATURE_SETS, FEATURES, add_features, load_raw
from .model import OptionNet
from .stats import hac_t
from .train import Scaler
from .surface import estimate_mid, smiles
from .cli import gpu, run


MIN_MID = 0.50          # tradable options: no penny options
MAX_SPREAD = 0.10       # bid/ask spread at most 10% of mid
TOP_K = 3               # options bought per day
FIRST_TEST = "2025-04-01"   # >= 6 months of history before the first out-of-sample pick



def make_labels(raw: pd.DataFrame, hold: int) -> pd.DataFrame:
    """Add exit_date, exit_bid and ret (buy at ask, sell at bid `hold` trading days later)."""
    # Real trading calendar, so `hold` means trading days even where snapshots are missing.
    cal = np.sort(pd.read_parquet(UNDERLYING_DIR / "SPY.parquet")["date"].to_numpy().astype("datetime64[ns]"))
    parts = []
    for _, r in raw.groupby("ticker"):
        dates = np.sort(r["date"].unique()).astype("datetime64[ns]")
        pos = np.searchsorted(cal, dates)
        exits = {}
        for d, i in zip(dates, pos):
            if i + hold >= len(cal):
                continue
            # Sell on the target day, or the first usable snapshot within 3 trading days after.
            last_ok = cal[min(i + hold + 3, len(cal) - 1)]
            j = np.searchsorted(dates, cal[i + hold])
            if j < len(dates) and dates[j] <= last_ok:
                exits[pd.Timestamp(d)] = pd.Timestamp(dates[j])
        parts.append(r.assign(exit_date=pd.to_datetime(r["date"].map(exits))))
    df = pd.concat(parts, ignore_index=True)

    ex = raw[["date", *KEY, "bid"]].rename(columns={"date": "exit_date", "bid": "bid_exit"})
    df = df.merge(ex, on=["exit_date", *KEY], how="left")

    # Not quoted on the exit day: estimate the mid from that day's surface, less half the spread.
    est, src = estimate_mid(df, smiles(raw), "exit_date")
    half_spread = (df["ask"] - df["bid"]) / df["mid"] / 2
    df["exit_exact"] = df["bid_exit"].notna()
    df["exit_source"] = np.where(df["exit_exact"], "quote", src)
    df["exit_bid"] = df["bid_exit"].fillna(pd.Series(est, index=df.index) * (1 - half_spread)).clip(lower=0)
    df["ret"] = df["exit_bid"] / df["ask"] - 1
    return df


def tradable(df: pd.DataFrame, hold: int) -> pd.DataFrame:
    exit_dte = (df["expiration"] - df["exit_date"]).dt.days
    m = (
        (df["mid"] >= MIN_MID)
        & ((df["ask"] - df["bid"]) / df["mid"] <= MAX_SPREAD)
        & (exit_dte >= 5)                 # never hold into the last days before expiry
        & df["iv"].between(0.01, 3.0)
    )
    return df[m]


def load(hold: int, ticker: str | None = None) -> pd.DataFrame:
    raw = load_raw(ticker)
    raw = raw[raw["spot"].notna()]
    df = add_features(make_labels(raw, hold))
    # Rows with no exit price (contract not quoted and not interpolatable) can't be scored.
    df = tradable(df, hold).dropna(subset=FEATURES + ["ret"]).reset_index(drop=True)
    df["dte_exit"] = (df["expiration"] - df["exit_date"]).dt.days
    return df



def fit_ensemble(train: pd.DataFrame, seeds: int = 3, epochs: int = 25, device="cpu", feats=None):
    """Small MLP ensemble predicting the after-cost return (winsorized)."""
    y = train["ret"].clip(*np.percentile(train["ret"], [1, 99])).to_numpy(np.float32)
    feats = feats or FEATURE_SETS["chain"]
    Xraw = train[feats].to_numpy(np.float64)
    s = Scaler().fit(Xraw)
    X = torch.from_numpy(s.transform(Xraw)).to(device)
    t = torch.from_numpy(train["ticker_id"].to_numpy().copy()).to(device)
    Y = torch.from_numpy(y).to(device)
    y_mu, y_sd = float(Y.mean()), float(Y.std()) + 1e-8
    models = []
    for seed in range(seeds):
        torch.manual_seed(seed)
        m = OptionNet(len(feats), len(TICKERS), width=64, depth=2, dropout=0.2).to(device)
        nn.init.normal_(m.head[1].weight, std=1e-3)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-3)
        loss_fn = nn.HuberLoss(delta=1.0)
        for _ in range(epochs):
            m.train()
            perm = torch.randperm(len(X), device=device)
            for i in range(0, len(X), 1024):
                idx = perm[i:i + 1024]
                loss = loss_fn(m(X[idx], t[idx]), (Y[idx] - y_mu) / y_sd)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        m.eval()
        models.append(m)
    return {"models": models, "scaler": s, "y_mu": y_mu, "y_sd": y_sd, "feats": feats}


@torch.no_grad()
def predict(ens, df: pd.DataFrame, device="cpu") -> np.ndarray:
    X = torch.from_numpy(ens["scaler"].transform(df[ens["feats"]].to_numpy(np.float64))).to(device)
    t = torch.from_numpy(df["ticker_id"].to_numpy().copy()).to(device)
    out = torch.stack([m(X, t) for m in ens["models"]]).mean(0).cpu().numpy()
    return out * ens["y_sd"] + ens["y_mu"]



def walk_forward(df: pd.DataFrame, device, feats=None) -> pd.DataFrame:
    """Out-of-sample predicted return for every row from FIRST_TEST on."""
    months = pd.period_range(FIRST_TEST, df["date"].max(), freq="M")
    parts = []
    for mo in months:
        start, end = mo.start_time, mo.end_time
        test = df[(df["date"] >= start) & (df["date"] <= end)]
        if test.empty:
            continue
        train = df[df["exit_date"] < start]          # purge: outcome known before the month
        ens = fit_ensemble(train, device=device, feats=feats)
        parts.append(test.assign(pred=predict(ens, test, device)))
    return pd.concat(parts)


def evaluate(oos: pd.DataFrame, hold: int, seed: int = 0) -> dict:
    """Daily cohorts of TOP_K picks; stats on non-overlapping cohorts."""
    rng = np.random.default_rng(seed)
    oos = oos.copy()
    oos["cheap_vol"] = oos["rv_20d"] - oos["iv_own"]      # simple rule: buy vol below realized

    def cohort(sel):
        return sel.groupby("date")["ret"].mean()

    strategies = {
        "NN picks (only if pred > 0)": cohort(oos[oos["pred"] > 0].sort_values("pred", ascending=False).groupby("date").head(TOP_K)),
        "NN top-3 always": cohort(oos.sort_values("pred", ascending=False).groupby("date").head(TOP_K)),
        "NN picks, real-quote exits only": cohort(oos[oos["pred"] > 0].sort_values("pred", ascending=False)
                                                  .groupby("date").head(TOP_K).query("exit_exact")),
        "NN bottom-3 (sanity)": cohort(oos.sort_values("pred").groupby("date").head(TOP_K)),
        "rule: cheapest vol vs realized": cohort(oos.sort_values("cheap_vol", ascending=False).groupby("date").head(TOP_K)),
        "random 3": cohort(oos.groupby("date", group_keys=False).apply(
            lambda g: g.sample(min(TOP_K, len(g)), random_state=int(rng.integers(1e9))), include_groups=False)
            .join(oos[["date"]])),
        "buy everything": cohort(oos),
    }
    rows = {}
    for name, c in strategies.items():
        # Entries `hold` days apart never overlap -> independent-ish samples for the t-stat.
        idx = np.arange(0, len(c), hold)
        nonover = c.iloc[idx]
        t = nonover.mean() / (nonover.std(ddof=1) / np.sqrt(len(nonover))) if len(nonover) > 2 else np.nan
        rows[name] = {
            "avg_trade_%": c.mean() * 100,
            "median_trade_%": c.median() * 100,
            "win_rate_%": (c > 0).mean() * 100,
            "days_traded": len(c),
            "t_stat": t,
            "t_all_days": hac_t(c, hold),
            # Account that puts 10% of capital into each (non-overlapping) cohort.
            "acct_10pct_sizing_%": (np.prod(1 + 0.10 * nonover.clip(lower=-1)) - 1) * 100,
        }
    return rows


def correlations(oos: pd.DataFrame) -> float:
    from scipy.stats import spearmanr
    return float(oos.groupby("date").apply(lambda g: spearmanr(g["pred"], g["ret"])[0], include_groups=False).mean())


def backtest(holds: list[int], device, feats=None) -> dict:
    report = {}
    for h in holds:
        df = load(h)
        oos = walk_forward(df, device, feats)
        res = evaluate(oos, h)
        ic = correlations(oos)
        exact = oos["exit_exact"].mean()
        print(f"\n===== hold {h} trading day(s): {oos['date'].nunique()} out-of-sample days "
              f"{oos['date'].min().date()} .. {oos['date'].max().date()}, "
              f"{exact:.0%} of exits at real quotes =====")
        print(f"rank correlation predicted vs actual return (daily avg): {ic:+.3f}")
        print(pd.DataFrame(res).T.round(2).to_string())
        nn_ = res["NN picks (only if pred > 0)"]
        verdict = (nn_["avg_trade_%"] > 0 and nn_["t_stat"] > 2
                   and nn_["t_all_days"] > 2
                   and nn_["avg_trade_%"] > res["random 3"]["avg_trade_%"]
                   and nn_["avg_trade_%"] > res["rule: cheapest vol vs realized"]["avg_trade_%"])
        print(f"VERDICT hold={h}: {'PASS - profitable after costs and significant' if verdict else 'FAIL - no reliable edge'}")
        report[h] = {"results": res, "rank_ic": ic, "pass": bool(verdict)}
    MODEL_DIR.mkdir(exist_ok=True)
    (MODEL_DIR / "picker_backtest.json").write_text(json.dumps(report, indent=2, default=float))
    return report


def pick(hold: int, device, feats=None) -> None:
    bt = MODEL_DIR / "picker_backtest.json"
    if bt.exists():
        rep = json.loads(bt.read_text())
        if not rep.get(str(hold), {}).get("pass"):
            print(f"WARNING: hold={hold} did NOT pass the walk-forward backtest. Picks below have no proven edge.\n")
    df = load(hold)
    raw = pd.read_parquet(PROCESSED_DIR / "dataset.parquet")
    today = raw["date"].max()
    # Today's chain has no exit yet: build features directly.
    cur = raw[raw["date"] == today].copy()
    cur["gap_days"] = cur["gap_days"].fillna(1)
    cur = add_features(cur)
    cur = cur[(cur["mid"] >= MIN_MID) & ((cur["ask"] - cur["bid"]) / cur["mid"] <= MAX_SPREAD)
              & ((cur["expiration"] - today).dt.days >= hold + 7)].dropna(subset=FEATURES)
    ens = fit_ensemble(df[df["exit_date"] <= today], device=device, feats=feats)
    cur["pred_ret_%"] = predict(ens, cur, device) * 100
    cur["type"] = np.where(cur["is_call"] == 1, "CALL", "PUT")
    out = cur.sort_values("pred_ret_%", ascending=False)[
        ["ticker", "type", "strike", "expiration", "bid", "ask", "iv", "pred_ret_%"]].head(10)
    print(f"{today.date()}: top options to buy, holding {hold} trading days (after spread costs)\n")
    print(out.round(3).to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["backtest", "pick"])
    p.add_argument("--hold", type=int, nargs="+", default=[1, 5, 10])
    p.add_argument("--feature-set", choices=list(FEATURE_SETS), default="chain")
    args = p.parse_args()
    device = gpu()
    if args.cmd == "backtest":
        backtest(args.hold, device, FEATURE_SETS[args.feature_set])
    else:
        pick(args.hold[0], device, FEATURE_SETS[args.feature_set])


if __name__ == "__main__":
    run(main)
