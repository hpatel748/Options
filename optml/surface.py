"""Estimate an option's mid on a day it was not quoted, from that day's other quotes.

Always within one ticker, one date and one option type (call/put):
  strike : expiry is quoted     -> interpolate IV across its strikes (flat past the edges)
  term   : expiry is not quoted -> interpolate total variance between the quoted
           expiries on either side, at equal standardized moneyness log(K/S)/sqrt(T)
Expiries outside the quoted range are left missing, never extrapolated.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .baselines import bs_price, implied_vol


def smiles(raw: pd.DataFrame) -> dict:
    """(ticker, date, is_call) -> (spot, rate, {expiration: (dte, log(K/S), iv)})."""
    q = raw[["ticker", "date", "is_call", "expiration", "strike", "mid", "spot", "dte", "rate"]].copy()
    q["iv_bs"] = implied_vol(q["mid"], q["spot"], q["strike"], q["dte"] / 365, q["rate"], q["is_call"])
    q = q.dropna(subset=["iv_bs"]).sort_values("strike")
    q["k"] = np.log(q["strike"] / q["spot"])
    out: dict = {}
    for (t, d, cp, e), g in q.groupby(["ticker", "date", "is_call", "expiration"]):
        if len(g) < 2:
            continue
        entry = out.setdefault((t, d, cp), (g["spot"].iloc[0], g["rate"].iloc[0], {}))
        entry[2][e] = (g["dte"].iloc[0], g["k"].to_numpy(), g["iv_bs"].to_numpy())
    return out


def estimate_mid(rows: pd.DataFrame, sm: dict, date_col: str):
    """Estimated mid on rows[date_col]. Returns (price, source) aligned to rows."""
    price = np.full(len(rows), np.nan)
    source = np.full(len(rows), "none", dtype=object)
    rows = rows.reset_index(drop=True)
    for (t, d, cp, e), idx in rows.groupby(["ticker", date_col, "is_call", "expiration"]).indices.items():
        if (t, d, cp) not in sm:
            continue
        spot, rate, by_exp = sm[(t, d, cp)]
        K = rows["strike"].to_numpy()[idx]
        k, T = np.log(K / spot), (e - d).days
        if T <= 0:
            continue
        if e in by_exp:
            _, ks, ivs = by_exp[e]
            iv, src = np.interp(k, ks, ivs), "strike"
        else:
            quoted = sorted((v for x, v in by_exp.items() if x != e), key=lambda v: v[0])
            lo = [v for v in quoted if v[0] < T]
            hi = [v for v in quoted if v[0] > T]
            if not lo or not hi:
                continue
            (T1, k1, v1), (T2, k2, v2) = lo[-1], hi[0]
            iv1 = np.interp(k * np.sqrt(T1 / T), k1, v1)
            iv2 = np.interp(k * np.sqrt(T2 / T), k2, v2)
            w = (T - T1) / (T2 - T1)
            iv, src = np.sqrt(((1 - w) * iv1 ** 2 * T1 + w * iv2 ** 2 * T2) / T), "term"
        price[idx] = bs_price(spot, K, T / 365, iv, rate, cp)
        source[idx] = src
    return price, source
