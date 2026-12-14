"""Feature engineering, target definition and time-based splits.

Every next-day option price change is split into three parts:

    mid_next - mid = time decay        spot & IV frozen                    (Black-Scholes)
                   + stock-move effect stock moves to spot_next, IV frozen (Black-Scholes)
                   + IV change         the option's implied vol moves      <- the network

The stock's direction is essentially unpredictable, so the network does NOT learn it.
It predicts the change in each option's own implied volatility (vol points):

    d_iv = iv_next_own - iv_own                     <- TARGET
    (iv_own / iv_next_own are inverted from today's / tomorrow's mid with our BS model)

The network also takes the stock's return r = log(S1 / S) as a *scenario input*,
so it learns how IV reacts to the move (spot-vol correlation, skew sliding):

  * given a stock price S1:  BS(S1, T - gap, iv_own + NN(x, r))
  * no view on the stock:    E_r[ BS(S e^r, T - gap, iv_own + NN(x, r)) ] with r drawn from a
                             zero-drift one-day move at realized vol (Gauss-Hermite quadrature)

Working in IV units weights a $0.50 option and a $50 option fairly. Rows where IV is
ill-defined (tiny vega: deep ITM / nearly expired) are not used for training; IV
barely moves their price anyway.

Everything in FEATURES is known at the close of `date`; nothing from next_date
(spot_next, bid_next, ...) is ever used as an input.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .baselines import bs_vega, decay_value, expected_move_value, implied_vol, move_value, own_iv
from .config import PROCESSED_DIR, TICKERS

TARGET = "d_iv"

# Training rows need a well-defined IV: at least $0.02 of price per vol point.
MIN_VEGA_PER_PT = 0.02

# Stock log return to the next snapshot (realized in training, a scenario at prediction).
SCENARIO = "scen_ret"

BASE_FEATURES = [
    # contract
    "log_moneyness", "tau", "sqrt_tau", "is_call",
    "mid_pct", "intrinsic_pct", "time_value_pct", "spread_pct",
    # option-implied
    "iv", "delta", "gamma_s", "theta_pct", "theta_gap_pct", "vega_pct", "rho_pct",
    "iv_minus_atm",
    # underlying
    "ret_1d", "ret_5d", "ret_20d", "rv_10d", "rv_20d", "range_pct",
    # ticker-level volatility regime
    "tk_iv_current", "tk_iv_change_1w", "tk_iv_rank", "iv_hv_spread",
    # macro / calendar
    "rate", "gap_days", "dow",
]
CHAIN_FEATURES = [
    # skew / term structure of this ticker's chain
    "tk_skew", "tk_term",
    # earnings (IV builds into the report, then collapses)
    "days_to_earn_y", "earn_in_gap", "earn_before_exp",
]
MARKET_FEATURES = [
    # market regime (VIX term structure) - same value for every option on a day
    "vix", "vix_short", "vix_term", "vix_chg_5d",
]
FEATURE_SETS = {
    "base": BASE_FEATURES,
    "chain": BASE_FEATURES + CHAIN_FEATURES,
    "all": BASE_FEATURES + CHAIN_FEATURES + MARKET_FEATURES,
}
FEATURES = FEATURE_SETS["all"]      # every column that load_dataset guarantees is present

# Default chronological split.
TRAIN_END = "2025-12-31"
VAL_END = "2026-06-30"


def load_raw(ticker: str | None = None) -> pd.DataFrame:
    """The training dataset, or one ticker's rows. Stocks kept out of training live in
    their own file: python -m optml.build --tickers AMD --out unseen_AMD.parquet"""
    if ticker is None or ticker in TICKERS:
        raw = pd.read_parquet(PROCESSED_DIR / "dataset.parquet")
        return raw if ticker is None else raw[raw["ticker"] == ticker]
    path = PROCESSED_DIR / f"unseen_{ticker}.parquet"
    if not path.exists():
        raise SystemExit(f"no data for {ticker}: run\n  python -m optml.download --tickers {ticker}\n"
                         f"  python -m optml.build --tickers {ticker} --out {path.name}")
    return pd.read_parquet(path)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    s = df["spot"]
    df["tau"] = df["dte"] / 365.0
    df["sqrt_tau"] = np.sqrt(df["tau"])
    df["mid_pct"] = df["mid"] / s * 100
    df["intrinsic_pct"] = df["intrinsic"] / s * 100
    df["time_value_pct"] = (df["mid"] - df["intrinsic"]) / s * 100
    df["gamma_s"] = df["gamma"] * s
    df["theta_pct"] = df["theta"] / s * 100
    df["theta_gap_pct"] = df["theta"] * df["gap_days"] / s * 100
    df["vega_pct"] = df["vega"] / s * 100
    df["rho_pct"] = df["rho"] / s * 100
    df["iv_minus_atm"] = df["iv"] - df["tk_iv_current"]
    df["tk_iv_change_1w"] = df["tk_iv_current"] - df["tk_iv_week_ago"]
    rng = (df["tk_iv_year_high"] - df["tk_iv_year_low"]).replace(0, np.nan)
    df["tk_iv_rank"] = (df["tk_iv_current"] - df["tk_iv_year_low"]) / rng
    df["iv_hv_spread"] = df["tk_iv_current"] - df["rv_20d"]
    df["dow"] = df["date"].dt.day_of_week
    df["days_to_earn_y"] = df["days_to_earn"] / 365
    # Works for today's chain too (no next_date yet): report lands before the next snapshot.
    df["earn_in_gap"] = (df["days_to_earn"] <= df["gap_days"]).astype("int8")
    iv = own_iv(df)
    df["iv_own"] = iv
    df["vega_pt"] = bs_vega(s, df["strike"], df["dte"] / 365, iv, df["rate"]) / 100  # $ per vol point
    df["decay_usd"] = decay_value(df, iv)
    df["emove_usd"] = expected_move_value(df, df["rv_20d"].fillna(df["iv"]).to_numpy(), iv)
    has_next = df["spot_next"].notna() & df["mid_next"].notna()
    df["move_usd"] = np.where(has_next, move_value(df, df["spot_next"].fillna(df["spot"]), iv), np.nan)
    iv_next = implied_vol(df["mid_next"].fillna(0), df["spot_next"].fillna(df["spot"]), df["strike"],
                          (df["dte"] - df["gap_days"]).clip(lower=0.5) / 365, df["rate"], df["is_call"])
    df["iv_next_own"] = np.where(has_next, iv_next, np.nan)
    df[TARGET] = df["iv_next_own"] - df["iv_own"]
    df[SCENARIO] = np.log(df["spot_next"] / df["spot"])
    df["ticker_id"] = df["ticker"].map({t: i for i, t in enumerate(TICKERS)}).fillna(-1).astype("int64")  # -1 = unseen
    return df


def filter_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Keep liquid, well-defined rows that have a target."""
    m = (
        df["mid_next"].notna()
        & df["spot"].notna()
        & (df["mid"] >= 0.10)
        & (df["spread_pct"] <= 0.5)
        & df["dte"].between(2, 120)
        & (df["gap_days"] <= 5)          # skip long holes in the data
        & df["iv"].between(0.01, 3.0)
    )
    return df[m]


def load_dataset() -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED_DIR / "dataset.parquet")
    df = filter_rows(add_features(df))
    df = df.dropna(subset=FEATURES + ["iv_own", "decay_usd", "emove_usd", "move_usd"]).reset_index(drop=True)
    return df


def split(df: pd.DataFrame, train_end: str = TRAIN_END, val_end: str = VAL_END):
    # Purge: a training row's target date must not reach into validation.
    train = df[df["next_date"] <= train_end]
    val = df[(df["date"] > train_end) & (df["next_date"] <= val_end)]
    test = df[df["date"] > val_end]
    return train, val, test
