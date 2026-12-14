"""Forecast SPY's volatility, compare with the options market (VIX), and use it to time vol selling.

    python -m optml.volforecast

Everything below was fixed BEFORE any result was seen.

Realized volatility (RV) of a day = squared overnight log return (previous close -> open) + the sum of
squared 5-minute log returns in the regular session (Alpaca 1-minute bars, 2016 on).
Target: annualized realized vol over the next h trading days, h = 5 and 21:
    vol(t, h) = sqrt(252 / h * sum of RV over days t+1 .. t+h)       (everything known at the close of t)

A. FORECASTING. Split: train 2016-2021 | val 2022-2023 (early stopping) | test 2024-now (scored once).
   Contenders: VIX (h=21) / VIX9D (h=5) as the market's forecast; the same scaled by its average
   over-estimate on train ("VIX, debiased"); trailing realized vol; HAR (log-linear regression on the
   last day / week / month of RV, Corsi 2009); the neural net (residual MLP, 5-network ensemble) on
   RV, semivariances, returns and the VIX term structure. Errors are on log volatility.
   PASS: net error < every other contender on test, and the Diebold-Mariano t (net vs VIX) > 2.

B. TRADING. The condor and strangle of volsell.py with their train-chosen settings (16 delta, stop at
   2x credit, hold to expiry). Open a position only if the 21-day forecast < the position's at-the-money
   implied vol x (1 - m), m chosen on train from 0, 0.1, 0.2. Forecasts for trades come from models
   refit every January on all earlier data only (walk-forward). Split by entry: train 2019-2021 |
   val 2022-2023 | test 2024-now.
   PASS (each structure): filtered beats unfiltered per trade in val AND test, and the filtered test
   mean > 0 with t > 2.3.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import torch
import yfinance as yf
from torch import nn

from .alpaca import load as load_minutes
from .config import DATA_DIR
from .volsell import TRAIN_END, VAL_END
from .model import OptionNet
from .stats import hac_t
from .cli import run

HORIZONS = (5, 21)
T_PASS_A, T_PASS_B = 2.0, 2.3



def daily_rv() -> pd.DataFrame:
    b = load_minutes("SPY")
    day = b.index.normalize()
    full = b.groupby(day).apply(lambda g: g.index[-1].hour * 60 + g.index[-1].minute >= 15 * 60 + 59
                                or g.index[-1].hour * 60 + g.index[-1].minute >= 12 * 60 + 59 and len(g) < 300)
    five = b["Close"].groupby(day).apply(lambda s: s.resample("5min").last().dropna())
    r5 = np.log(five).groupby(level=0).diff().dropna()
    out = pd.DataFrame({
        "rv_in": (r5 ** 2).groupby(level=0).sum(),
        "rv_down": (r5.clip(upper=0) ** 2).groupby(level=0).sum(),
        "open": b["Open"].groupby(day).first(), "close": b["Close"].groupby(day).last()})
    out = out[full.reindex(out.index).fillna(False)]
    out["on"] = np.log(out["open"] / out["close"].shift())
    out["rv"] = out["rv_in"] + out["on"].fillna(0) ** 2
    out["ret"] = np.log(out["close"] / out["close"].shift())
    return out.iloc[1:]


def vix() -> pd.DataFrame:
    cols = {}
    for s, n in [("^VIX", "vix"), ("^VIX9D", "vix9d"), ("^VIX3M", "vix3m")]:
        c = yf.Ticker(s).history(start="2015-06-01")["Close"]
        c.index = c.index.tz_localize(None).normalize()
        cols[n] = c / 100
    return pd.DataFrame(cols)


def dataset() -> pd.DataFrame:
    d = daily_rv().join(vix(), how="left").ffill()
    ann = lambda x: np.sqrt(252 * x)                                               # noqa: E731
    f = pd.DataFrame(index=d.index)
    f["lv_d"] = np.log(ann(d["rv"]))
    f["lv_w"] = np.log(ann(d["rv"].rolling(5).mean()))
    f["lv_m"] = np.log(ann(d["rv"].rolling(22).mean()))
    f["ldown_d"] = np.log(ann(d["rv_down"]) + 1e-4)
    f["ldown_w"] = np.log(ann(d["rv_down"].rolling(5).mean()) + 1e-4)
    f["on_abs"] = d["on"].abs()
    f["ret_d"], f["ret_w"] = d["ret"], d["ret"].rolling(5).sum()
    f["ret_m"] = d["ret"].rolling(22).sum()
    f["neg_d"] = np.minimum(d["ret"], 0)
    for c in ("vix", "vix9d", "vix3m"):
        f[f"l{c}"] = np.log(d[c])
    f["term_short"], f["term_long"] = f["lvix9d"] - f["lvix"], f["lvix3m"] - f["lvix"]
    f["vix_chg_w"] = f["lvix"].diff(5)
    f["dow"] = d.index.day_of_week
    for h in HORIZONS:
        fut = d["rv"][::-1].rolling(h).sum()[::-1].shift(-1)                       # days t+1 .. t+h
        f[f"y{h}"] = np.log(np.sqrt(252 / h * fut))
    return f.dropna(subset=[c for c in f.columns if not c.startswith("y")])


HAR = ["lv_d", "lv_w", "lv_m"]
NN_FEATS = ["lv_d", "lv_w", "lv_m", "ldown_d", "ldown_w", "on_abs", "ret_d", "ret_w", "ret_m", "neg_d",
            "lvix", "lvix9d", "lvix3m", "term_short", "term_long", "vix_chg_w", "dow"]



def fit_har(tr, h, cols=HAR):
    X = np.column_stack([np.ones(len(tr)), tr[cols].to_numpy()])
    beta = np.linalg.lstsq(X, tr[f"y{h}"].to_numpy(), rcond=None)[0]
    return lambda d: np.column_stack([np.ones(len(d)), d[cols].to_numpy()]) @ beta


def fit_nn(tr, va, h, seeds=5, device="cpu"):
    X, y = tr[NN_FEATS].to_numpy(np.float64), tr[f"y{h}"].to_numpy(np.float64)
    mu, sd = X.mean(0), X.std(0) + 1e-8
    ym, ys = y.mean(), y.std()
    T = lambda d: torch.tensor((d[NN_FEATS].to_numpy(np.float64) - mu) / sd, dtype=torch.float32, device=device)  # noqa: E731
    Xt, yt = T(tr), torch.tensor((y - ym) / ys, dtype=torch.float32, device=device)
    Xv, yv = (T(va), torch.tensor((va[f"y{h}"].to_numpy() - ym) / ys, dtype=torch.float32, device=device)) if va is not None else (None, None)
    zero = lambda n: torch.zeros(n, dtype=torch.long, device=device)              # noqa: E731
    models = []
    for s in range(seeds):
        torch.manual_seed(s)
        m = OptionNet(len(NN_FEATS), 1, width=64, depth=2, emb_dim=2, dropout=0.1).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-3)
        best, state, bad = np.inf, None, 0
        for _ in range(300):
            m.train()
            perm = torch.randperm(len(Xt), device=device)
            for i in range(0, len(Xt), 128):
                idx = perm[i:i + 128]
                loss = nn.functional.mse_loss(m(Xt[idx], zero(len(idx))), yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            if Xv is None:
                continue
            m.eval()
            with torch.no_grad():
                v = nn.functional.mse_loss(m(Xv, zero(len(Xv))), yv).item()
            if v < best:
                best, bad, state = v, 0, {k: t.clone() for k, t in m.state_dict().items()}
            else:
                bad += 1
                if bad >= 20:
                    break
        if state is not None:
            m.load_state_dict(state)
        m.eval()
        models.append(m)

    def predict(d):
        with torch.no_grad():
            x = T(d)
            return torch.stack([m(x, zero(len(x))) for m in models]).mean(0).cpu().numpy() * ys + ym
    return predict


def dm_t(e_a, e_b, h):
    """Diebold-Mariano t: positive = forecast A has the smaller squared error. HAC with h-1 lags."""
    return hac_t(np.asarray(e_b) ** 2 - np.asarray(e_a) ** 2, h - 1, min_n=0)



def part_a(f: pd.DataFrame) -> None:
    for h in HORIZONS:
        d = f.dropna(subset=[f"y{h}"])
        tr, va, te = d[d.index <= TRAIN_END], d[(d.index > TRAIN_END) & (d.index <= VAL_END)], d[d.index > VAL_END]
        tr = tr.iloc[:-h] if len(tr) > h else tr           # targets must not reach into validation
        mkt = "lvix" if h == 21 else "lvix9d"
        bias = (tr[f"y{h}"] - tr[mkt]).mean()
        cands = {
            f"market ({mkt[1:].upper()})": lambda x: x[mkt].to_numpy(),
            "market, debiased": lambda x: x[mkt].to_numpy() + bias,
            "recent realized vol": lambda x: (x["lv_w"] if h == 5 else x["lv_m"]).to_numpy(),
            "HAR": fit_har(tr, h),
            "HAR + VIX": fit_har(tr, h, HAR + ["lvix", "lvix9d"]),
            "neural net": fit_nn(tr, va, h),
        }
        y = te[f"y{h}"].to_numpy()
        err = {k: fn(te) - y for k, fn in cands.items()}
        rows = {k: {"rmse_log": np.sqrt(np.mean(e ** 2)), "mae_vol_pts": np.mean(np.abs(np.exp(e + y) - np.exp(y))) * 100,
                    "bias_vol_pts": np.mean(np.exp(e + y) - np.exp(y)) * 100,
                    "corr": np.corrcoef(e + y, y)[0, 1]} for k, e in err.items()}
        out = pd.DataFrame(rows).T
        nn_err = err["neural net"]
        others = {k: v for k, v in err.items() if k != "neural net"}
        t_mkt = dm_t(nn_err, err[f"market ({mkt[1:].upper()})"], h)
        out["DM_t_net_better"] = [dm_t(nn_err, err[k], h) if k != "neural net" else np.nan for k in out.index]
        ok = all(np.mean(nn_err ** 2) < np.mean(e ** 2) for e in others.values()) and t_mkt > T_PASS_A
        print(f"\n===== A. next {h} trading days | train {len(tr)} days, val {len(va)}, test {len(te)} "
              f"({te.index.min():%Y-%m-%d}..{te.index.max():%Y-%m-%d}) | test realized vol avg "
              f"{np.exp(y).mean() * 100:.1f}% =====")
        print(out.round(3).to_string())
        print(f"VERDICT A (h={h}): {'PASS' if ok else 'FAIL'}")



def walk_forward_forecast(f: pd.DataFrame, h: int = 21) -> pd.Series:
    """Neural-net forecasts for 2019 on, each year fit on earlier years only."""
    out = []
    d = f.dropna(subset=[f"y{h}"])
    for year in range(2019, f.index.max().year + 1):
        start = pd.Timestamp(f"{year}-01-01")
        past = d[d.index < start - pd.Timedelta(days=40)]                # targets fully known before the year
        va = past[past.index >= past.index.max() - pd.Timedelta(days=365)]
        tr = past[past.index < va.index.min()]
        model = fit_nn(tr, va, h)
        cur = f[(f.index >= start) & (f.index < pd.Timestamp(f"{year + 1}-01-01"))]
        if len(cur):
            out.append(pd.Series(model(cur), index=cur.index))
    return np.exp(pd.concat(out))


def part_b(f: pd.DataFrame) -> None:
    from . import volsell
    fc = walk_forward_forecast(f)
    df = volsell.chains()
    by_day = {d: g for d, g in df.groupby("date")}
    sm = volsell.smiles(df)
    spot = volsell.spy_daily().set_index("date")["spot"]
    for structure in ("strangle", "condor"):
        t = volsell.run(df, by_day, sm, spot, structure, 0.16, None, 2.0, 0)
        atm = []
        for _, r in t.iterrows():
            day = by_day[r["entry"]]
            e = day[(day["dte"].between(25, 70))]
            e = e[e["expiration"] == e.loc[(e["dte"] - 35).abs().idxmin(), "expiration"]]
            k = e.loc[(np.log(e["strike"] / e["spot"])).abs().nsmallest(4).index, "iv"].mean()
            atm.append(k)
        t["atm_iv"] = atm
        t["forecast"] = fc.reindex(t["entry"]).to_numpy()
        t = t.dropna(subset=["forecast", "atm_iv"])
        parts = volsell.parts(t)
        best_m = max((0.0, 0.1, 0.2), key=lambda m: parts[0].loc[parts[0]["forecast"] < parts[0]["atm_iv"] * (1 - m), "ret_%"].mean())
        keep = t["forecast"] < t["atm_iv"] * (1 - best_m)
        rows = {}
        for name, p in zip(("train", "val", "test"), volsell.parts(t)):
            k = p["forecast"] < p["atm_iv"] * (1 - best_m)
            rows[name] = {"all: trades": len(p), "all: per trade %": p["ret_%"].mean(),
                          "filtered: trades": int(k.sum()), "filtered: per trade %": p.loc[k, "ret_%"].mean(),
                          "filtered: win %": (p.loc[k, "ret_%"] > 0).mean() * 100,
                          "filtered: t": hac_t(p.loc[k, "ret_%"].to_numpy(), 5, min_n=10),
                          "skipped: per trade %": p.loc[~k, "ret_%"].mean()}
        res = pd.DataFrame(rows).T
        ok = (res.loc["val", "filtered: per trade %"] > res.loc["val", "all: per trade %"]
              and res.loc["test", "filtered: per trade %"] > res.loc["test", "all: per trade %"]
              and res.loc["test", "filtered: per trade %"] > 0 and res.loc["test", "filtered: t"] > T_PASS_B)
        print(f"\n===== B. {structure.upper()}: trade only if forecast < ATM implied vol x (1 - {best_m}) "
              f"(margin chosen on train) =====")
        print(res.round(2).to_string())
        print(f"VERDICT B ({structure}): {'PASS' if ok else 'FAIL'}")
        t.assign(traded=keep).to_csv(DATA_DIR / f"volforecast_{structure}.csv", index=False)


def main() -> None:
    warnings.filterwarnings("ignore")
    f = dataset()
    print(f"SPY daily realized vol from minute bars: {len(f)} days {f.index.min():%Y-%m-%d} .. {f.index.max():%Y-%m-%d}")
    part_a(f)
    part_b(f)


if __name__ == "__main__":
    run(main)
