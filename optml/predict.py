"""Predict the next trading day's mid price for every contract on a given date.

    python -m optml.predict                          # latest date, no view on the stock
    python -m optml.predict --spot 700               # if SPY closes at $700 tomorrow
    python -m optml.predict --move -2                # if SPY falls 2% tomorrow
    python -m optml.predict --ticker NVDA --move 3
    python -m optml.predict --date 2026-11-20 --out preds.csv

Run `python -m optml.download` and `python -m optml.build` first so the dataset
includes the date you want.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from .features import add_features, load_raw
from .model import OptionNet
from .config import MODEL_DIR
from .train import FrozenIV, Predictor, Scaler
from .cli import run


def load_predictor(path=MODEL_DIR / "option_net.pt", device="cpu") -> Predictor:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    models = []
    for sd in ckpt["state_dicts"]:
        m = OptionNet(len(ckpt["features"]) + 1, len(ckpt["tickers"]), cfg["width"], cfg["depth"],
                      dropout=cfg["dropout"])
        m.load_state_dict(sd)
        models.append(m)
    return Predictor(models, Scaler.from_state(ckpt["scaler"]), device, ckpt["features"])


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Features for rows that may have no next snapshot yet (e.g. today's chain)."""
    df = df.copy()
    # Next snapshot is the next trading day: 1 calendar day, or 3 over a weekend.
    default_gap = pd.Series(np.where(df["date"].dt.day_of_week == 4, 3, 1), index=df.index)
    df["gap_days"] = df["gap_days"].fillna(default_gap)
    df = add_features(df)
    df = df[(df["mid"] > 0) & (df["dte"] > df["gap_days"])]
    return df.dropna(subset=[c for c in ("iv_own", "rv_20d") if c in df] + ["log_moneyness"])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--date", default=None, help="YYYY-MM-DD (default: latest in dataset)")
    p.add_argument("--ticker", default="SPY")
    view = p.add_mutually_exclusive_group()
    view.add_argument("--spot", type=float, help="assumed next-day stock close")
    view.add_argument("--move", type=float, help="assumed next-day stock move in %%")
    p.add_argument("--out", default=None, help="optional CSV path")
    args = p.parse_args()

    data = load_raw(args.ticker.upper())
    if data.empty:
        raise SystemExit(f"no data for {args.ticker}")
    day = pd.Timestamp(args.date) if args.date else data["date"].max()
    df = data[data["date"] == day]
    if df.empty:
        raise SystemExit(f"no rows for {day.date()}")
    df = prepare(df)

    nn, bs = load_predictor(), FrozenIV()
    spot = df["spot"].iloc[0]
    if args.spot is not None or args.move is not None:
        s1 = args.spot if args.spot is not None else spot * (1 + args.move / 100)
        s1 = np.full(len(df), s1)
        label = f"if the stock closes at ${s1[0]:.2f} ({(s1[0] / spot - 1) * 100:+.2f}%)"
        df["pred_mid"] = nn.price_given_spot(df, s1)
        df["bs_mid"] = bs.price_given_spot(df, s1)
        df["pred_iv"] = np.clip(df["iv_own"] + nn.d_iv(df, np.log(s1 / spot)), 0.01, 5)
    else:
        label = "with no view on the stock's direction"
        df["pred_mid"] = nn.price_no_view(df)
        df["bs_mid"] = bs.price_no_view(df)
        df["pred_iv"] = np.clip(df["iv_own"] + nn.d_iv(df, np.zeros(len(df))), 0.01, 5)
    df["pred_change"] = df["pred_mid"] - df["mid"]
    df["type"] = np.where(df["is_call"] == 1, "C", "P")

    cols = ["ticker", "expiration", "strike", "type", "bid", "ask", "mid", "iv_own", "pred_iv",
            "bs_mid", "pred_mid", "pred_change"]
    out = df[cols].sort_values(["expiration", "strike", "type"]).rename(columns={"iv_own": "iv"})
    print(f"{day.date()}  spot ${spot:.2f}  ->  next-day predictions {label}\n")
    with pd.option_context("display.width", 200):
        print(out.round(3).to_string(index=False, max_rows=60))
    if args.out:
        out.to_csv(args.out, index=False)
        print(f"\nwrote {len(out)} predictions to {args.out}")


if __name__ == "__main__":
    run(main)
