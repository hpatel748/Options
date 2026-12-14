"""Simple benchmarks the neural network has to beat.

naive : the option price does not change.
bs    : Black-Scholes time decay. Keep spot and IV fixed, roll time forward
        by gap_days, and apply the model's price change to today's mid.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import norm


def bs_price(spot, strike, tau, iv, rate, is_call):
    spot, strike, tau, iv, rate, is_call = map(np.asarray, (spot, strike, tau, iv, rate, is_call))
    tau = np.maximum(tau, 1e-6)
    vol_t = iv * np.sqrt(tau)
    d1 = (np.log(spot / strike) + (rate + 0.5 * iv ** 2) * tau) / vol_t
    d2 = d1 - vol_t
    sgn = np.where(is_call == 1, 1.0, -1.0)     # put = -(call formula at -d1, -d2)
    return sgn * (spot * ndtr(sgn * d1) - strike * np.exp(-rate * tau) * ndtr(sgn * d2))


def implied_vol(price, spot, strike, tau, rate, is_call, lo=1e-4, hi=5.0, iters=60):
    """Vectorized Black-Scholes implied volatility by bisection (NaN if no solution)."""
    price, spot, strike, tau, rate, is_call = map(
        lambda a: np.asarray(a, dtype=float), (price, spot, strike, tau, rate, is_call))
    a = np.full(price.shape, lo)
    b = np.full(price.shape, hi)
    p_lo = bs_price(spot, strike, tau, a, rate, is_call)
    p_hi = bs_price(spot, strike, tau, b, rate, is_call)
    ok = (price > p_lo) & (price < p_hi)
    for _ in range(iters):
        m = (a + b) / 2
        above = bs_price(spot, strike, tau, m, rate, is_call) > price
        b = np.where(above, m, b)
        a = np.where(above, a, m)
    return np.where(ok, (a + b) / 2, np.nan)


def naive(df: pd.DataFrame) -> np.ndarray:
    return df["mid"].to_numpy()


def own_iv(df: pd.DataFrame) -> np.ndarray:
    """IV implied by the option's own mid, so BS(today) == mid exactly.
    Falls back to DoltHub's IV when the mid can't be inverted (e.g. below intrinsic)."""
    iv = implied_vol(df["mid"], df["spot"], df["strike"], df["dte"] / 365, df["rate"], df["is_call"])
    return np.where(np.isnan(iv), df["iv"].to_numpy(), iv)


def _iv(df, iv):
    return own_iv(df) if iv is None else iv


def decay_value(df: pd.DataFrame, iv=None) -> np.ndarray:
    """$ change from time passing (spot and IV fixed): BS(S, T-gap) - BS(S, T)."""
    iv = _iv(df, iv)
    a = dict(spot=df["spot"], strike=df["strike"], iv=iv, rate=df["rate"], is_call=df["is_call"])
    return bs_price(tau=(df["dte"] - df["gap_days"]) / 365, **a) - bs_price(tau=df["dte"] / 365, **a)


def move_value(df: pd.DataFrame, spot_next, iv=None) -> np.ndarray:
    """$ change from the stock moving to spot_next (IV fixed, after time decay):
    BS(S_next, T-gap) - BS(S, T-gap). Includes delta and gamma (convexity)."""
    iv = _iv(df, iv)
    tau1 = (df["dte"] - df["gap_days"]) / 365
    a = dict(strike=df["strike"], tau=tau1, iv=iv, rate=df["rate"], is_call=df["is_call"])
    return bs_price(spot=np.asarray(spot_next, float), **a) - bs_price(spot=df["spot"], **a)


# 9-point Gauss-Hermite rule for E[f(Z)], Z ~ N(0, 1).
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(9)
_GH_W = _GH_W / _GH_W.sum()


def expected_move_value(df: pd.DataFrame, vol, iv=None, dt: float = 1 / 252) -> np.ndarray:
    """E[move_value] when the stock takes a zero-drift lognormal step with
    annualized volatility `vol` over one trading day. Always >= 0 for long options
    (convexity); this is what offsets time decay on a no-direction view."""
    iv = _iv(df, iv)
    vol = np.asarray(vol, float)
    s = df["spot"].to_numpy()
    a = dict(strike=df["strike"], tau=(df["dte"] - df["gap_days"]) / 365, iv=iv, rate=df["rate"], is_call=df["is_call"])
    base = bs_price(spot=s, **a)
    total = np.zeros(len(df))
    for x, w in zip(_GH_X, _GH_W):
        total += w * (bs_price(spot=s * np.exp(vol * np.sqrt(dt) * x - 0.5 * vol ** 2 * dt), **a) - base)
    return total


def bs_vega(spot, strike, tau, iv, rate):
    """$ change per 1.00 (100 vol points) of IV."""
    spot, strike, tau, iv, rate = map(lambda a: np.asarray(a, float), (spot, strike, tau, iv, rate))
    tau = np.maximum(tau, 1e-6)
    d1 = (np.log(spot / strike) + (rate + 0.5 * iv ** 2) * tau) / (iv * np.sqrt(tau))
    return spot * norm.pdf(d1) * np.sqrt(tau)


def price_next(df: pd.DataFrame, iv_next, spot_next) -> np.ndarray:
    """Next-snapshot price = BS(S_next, T - gap, iv_next)."""
    return bs_price(spot=np.asarray(spot_next, float), strike=df["strike"], tau=(df["dte"] - df["gap_days"]) / 365,
                    iv=np.asarray(iv_next, float), rate=df["rate"], is_call=df["is_call"])

