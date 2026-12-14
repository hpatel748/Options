"""Train the option network and compare it to Black-Scholes baselines.

    python -m optml.train                       # default: ensemble of 5 networks
    python -m optml.train --seeds 1 --verbose   # single network, per-epoch log

The network predicts each option's implied-volatility change given a stock-return
scenario (see optml/features.py). Prices follow from Black-Scholes, either for a
given next-day stock price or averaged over a zero-drift move (no view).

Saves models/option_net.pt (weights + scaler + config) and models/metrics.json.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import baselines
from .config import MODEL_DIR, TICKERS
from .features import (FEATURE_SETS, MIN_VEGA_PER_PT, SCENARIO, TARGET, TRAIN_END, VAL_END,
                       load_dataset, split)
from .model import OptionNet
from .cli import gpu, run

TRADING_DT = 1 / 252



class Scaler:
    """Standardize inputs with robust clipping (fit on training data only)."""

    def fit(self, X: np.ndarray):
        self.lo, self.hi = np.nanpercentile(X, [0.5, 99.5], axis=0)
        Xc = np.clip(X, self.lo, self.hi)
        self.mean, self.std = Xc.mean(0), Xc.std(0) + 1e-8
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((np.clip(X, self.lo, self.hi) - self.mean) / self.std).astype(np.float32)

    def state(self):
        return {k: getattr(self, k).tolist() for k in ("lo", "hi", "mean", "std")}

    @classmethod
    def from_state(cls, s):
        obj = cls()
        for k, v in s.items():
            setattr(obj, k, np.asarray(v))
        return obj



class Predictor:
    """An ensemble of networks + scaler that turns (features, return scenario) into prices."""

    def __init__(self, models: list[nn.Module], scaler: Scaler, device="cpu", features=None):
        self.models, self.scaler, self.device = models, scaler, device
        self.features = list(features) if features is not None else FEATURE_SETS["chain"]

    @torch.no_grad()
    def d_iv(self, df: pd.DataFrame, ret: np.ndarray, batch: int = 65536) -> np.ndarray:
        X = df[self.features].to_numpy(np.float64)
        X = np.column_stack([X, np.asarray(ret, float)])
        X = torch.from_numpy(self.scaler.transform(X)).to(self.device)
        t = torch.from_numpy(df["ticker_id"].to_numpy().copy()).to(self.device)
        preds = []
        for m in self.models:
            m.eval()
            preds.append(torch.cat([m(X[i:i + batch], t[i:i + batch]) for i in range(0, len(X), batch)]))
        return torch.stack(preds).mean(0).float().cpu().numpy()

    def price_given_spot(self, df: pd.DataFrame, spot_next) -> np.ndarray:
        spot_next = np.asarray(spot_next, float)
        ret = np.log(spot_next / df["spot"].to_numpy())
        iv1 = np.clip(df["iv_own"].to_numpy() + self.d_iv(df, ret), 0.01, 5.0)
        return baselines.price_next(df, iv1, spot_next=spot_next)

    def price_no_view(self, df: pd.DataFrame) -> np.ndarray:
        """E over a zero-drift one-day move at realized vol (Gauss-Hermite)."""
        vol = df["rv_20d"].fillna(df["iv"]).to_numpy()
        s = df["spot"].to_numpy()
        out = np.zeros(len(df))
        for x, w in zip(baselines._GH_X, baselines._GH_W):
            r = vol * np.sqrt(TRADING_DT) * x - 0.5 * vol ** 2 * TRADING_DT
            out += w * self.price_given_spot(df, s * np.exp(r))
        return out


class FrozenIV(Predictor):
    """Baseline: Black-Scholes with today's IV carried forward (d_iv = 0)."""

    def __init__(self):
        pass

    def d_iv(self, df, ret, batch=0):
        return np.zeros(len(df))



def price_metrics(df: pd.DataFrame, pred_mid: np.ndarray) -> dict:
    true = df["mid_next"].to_numpy()
    err = pred_mid - true
    has_q = df["bid_next"].notna().to_numpy()
    inside = (pred_mid[has_q] >= df["bid_next"].to_numpy()[has_q]) & (pred_mid[has_q] <= df["ask_next"].to_numpy()[has_q])
    return {
        "mae_$": float(np.mean(np.abs(err))),
        "rmse_$": float(np.sqrt(np.mean(err ** 2))),
        "mape_%": float(np.mean(np.abs(err) / true.clip(min=0.05)) * 100),
        "inside_next_spread_%": float(inside.mean() * 100),
        "n": int(len(df)),
    }


def report(title: str, df: pd.DataFrame, preds: dict[str, np.ndarray]) -> dict:
    rows = {k: price_metrics(df, v) for k, v in preds.items()}
    print(f"\n=== {title} ({len(df):,} rows) ===")
    print(pd.DataFrame(rows).T.drop(columns="n").round(4).to_string())
    return rows



def train_one(fit: pd.DataFrame, val: pd.DataFrame, scaler: Scaler, args, seed: int, device,
              feats: list[str]) -> nn.Module:
    inputs = feats + [SCENARIO]
    torch.manual_seed(seed)
    np.random.seed(seed)
    X = torch.from_numpy(scaler.transform(fit[inputs].to_numpy(np.float64))).to(device)
    t = torch.from_numpy(fit["ticker_id"].to_numpy().copy()).to(device)
    y = torch.from_numpy(fit[TARGET].to_numpy(np.float32)).to(device)
    y_scale = float(y.std())

    model = OptionNet(len(inputs), len(TICKERS), args.width, args.depth, dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = (len(X) + args.batch - 1) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps)
    loss_fn = nn.HuberLoss(delta=1.0)

    best, best_state, bad, epoch = np.inf, None, 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        perm = torch.randperm(len(X), device=device)
        for i in range(0, len(X), args.batch):
            idx = perm[i:i + args.batch]
            loss = loss_fn(model(X[idx], t[idx]) / y_scale, y[idx] / y_scale)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(idx)

        # Early-stop on price error given the actual next-day stock price.
        pred = Predictor([model], scaler, device, feats).price_given_spot(val, val["spot_next"])
        val_mae = float(np.mean(np.abs(pred - val["mid_next"].to_numpy())))
        flag = ""
        if val_mae < best:
            best, bad, flag = val_mae, 0, " *"
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if args.verbose:
            print(f"  epoch {epoch:3d}  loss {total / len(X):.4f}  val MAE|spot ${val_mae:.4f} "
                  f"({time.time() - t0:.1f}s){flag}")
        if bad >= args.patience:
            break
    model.load_state_dict(best_state)
    print(f"  seed {seed}: best val MAE|spot ${best:.4f} at epoch {epoch - bad}")
    return model


def segments(test: pd.DataFrame, preds: dict[str, np.ndarray]) -> dict:
    test = test.assign(
        dte_bucket=pd.cut(test["dte"], [0, 7, 21, 45, 120], labels=["2-7d", "8-21d", "22-45d", "46-120d"]),
        type=np.where(test["is_call"] == 1, "call", "put"),
        moneyness=pd.cut(test["log_moneyness"] * np.where(test["is_call"] == 1, -1, 1),
                         [-np.inf, -0.02, 0.02, np.inf], labels=["OTM", "ATM", "ITM"]),
        move=pd.cut(test[SCENARIO].abs(), [-1, 0.005, 0.01, 1], labels=["<0.5%", "0.5-1%", ">1%"]),
    )
    out = {}
    for col in ["ticker", "target_source", "type", "dte_bucket", "moneyness", "move"]:
        per = {}
        for k, g in test.groupby(col, observed=True):
            idx = test.index.get_indexer(g.index)
            per[str(k)] = {name: float(np.mean(np.abs(p[idx] - g["mid_next"].to_numpy())))
                           for name, p in preds.items()} | {"n": int(len(g))}
        print(f"\n=== test MAE $ by {col} (given actual next-day spot) ===")
        print(pd.DataFrame(per).T.round(4).to_string())
        out[col] = per
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--seeds", type=int, default=5, help="ensemble size")
    p.add_argument("--train-end", default=TRAIN_END)
    p.add_argument("--val-end", default=VAL_END)
    p.add_argument("--feature-set", choices=list(FEATURE_SETS), default="chain")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    device = gpu()

    df = load_dataset()
    train, val, test = split(df, args.train_end, args.val_end)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        if part.empty:
            raise SystemExit(f"{name} split is empty: is the download complete?")
        print(f"{name:5s}: {len(part):6,} rows  {part['date'].min().date()} .. {part['date'].max().date()}")

    # Fit only on rows with a well-defined IV change; winsorize broken quotes.
    fit = train[train[TARGET].notna() & (train["vega_pt"] >= MIN_VEGA_PER_PT)]
    lo, hi = np.percentile(fit[TARGET], [0.5, 99.5])
    fit = fit.assign(**{TARGET: fit[TARGET].clip(lo, hi)})
    print(f"fitting on {len(fit):,} rows (d_iv clipped to [{lo:+.3f}, {hi:+.3f}]), device {device}")

    feats = FEATURE_SETS[args.feature_set]
    scaler = Scaler().fit(fit[feats + [SCENARIO]].to_numpy(np.float64))
    models = [train_one(fit, val, scaler, args, seed, device, feats) for seed in range(args.seeds)]
    nn_pred, bs_pred = Predictor(models, scaler, device, feats), FrozenIV()

    results = {}
    for name, part in [("validation", val), ("test", test)]:
        results[name] = {
            "no_view": report(f"{name}: NO view on the stock (real-world forecast)", part, {
                "naive (no change)": baselines.naive(part),
                "BS, IV frozen": bs_pred.price_no_view(part),
                "neural net": nn_pred.price_no_view(part),
            }),
            "given_spot": report(f"{name}: GIVEN the actual next-day stock price", part, {
                "BS, IV frozen": bs_pred.price_given_spot(part, part["spot_next"]),
                "neural net": nn_pred.price_given_spot(part, part["spot_next"]),
            }),
        }
    results["test_segments_given_spot"] = segments(test, {
        "bs": bs_pred.price_given_spot(test, test["spot_next"]),
        "nn": nn_pred.price_given_spot(test, test["spot_next"]),
    })

    MODEL_DIR.mkdir(exist_ok=True)
    torch.save({
        "state_dicts": [m.state_dict() for m in models],
        "scaler": scaler.state(),
        "features": feats,
        "scenario": SCENARIO,
        "tickers": TICKERS,
        "config": vars(args),
    }, MODEL_DIR / "option_net.pt")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"\nsaved {MODEL_DIR / 'option_net.pt'} and metrics.json")


if __name__ == "__main__":
    run(main)
