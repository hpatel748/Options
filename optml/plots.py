"""Slide-ready figures for the project (16:9 PNGs, 1600 x 900).

    python -m optml.plots                 # all figures -> figures/
    python -m optml.plots --only 5 7      # just some

Figures are drawn from the saved results (models/*.json, data/*.csv) or recomputed from the data where
that is quick. A few test summaries that were only printed by their scripts are listed in RESULTS
below with the command that produced them.
"""
from __future__ import annotations

import argparse
import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                  # noqa: E402
import pandas as pd                                                 # noqa: E402

from .cli import run  # noqa: E402
from .config import DATA_DIR, MODEL_DIR, ROOT  # noqa: E402

OUT = ROOT / "figures"

# Palette
S1, S2, S3, S4, S5 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
GRAY, LIGHT = "#9c9c9c", "#d6d6d6"
INK, INK2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
GOOD, BAD = "#0aac23", "#dc3c3d"
BAND_VAL, BAND_TEST = "#f4f4f4", "#e9eef7"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8, "axes.titlesize": 15, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlecolor": INK, "axes.titlepad": 26, "figure.facecolor": "white", "axes.facecolor": "white",
    "legend.frameon": False, "legend.fontsize": 10, "savefig.dpi": 200,
    "text.parse_math": False,                       # "$" means dollars here, not math
})

# Printed test summaries (command that produced each is noted).
RESULTS = {
    # python -m optml.signal --freq 1d   (test 2020-2026)
    "signal_daily": {"next day": {"model": 54.1, "always up": 54.7, "last move continues": 50.4, "last move reverses": 49.6},
                     "next 5 days": {"model": 57.8, "always up": 59.7, "last move continues": 49.7, "last move reverses": 50.3}},
    # python -m optml.volforecast   (test 2024-2026, RMSE of log volatility)
    "vol_forecast": {"next 5 days": {"VIX9D (market)": 0.402, "recent realized": 0.398, "HAR": 0.342,
                                     "market, debiased": 0.310, "HAR + VIX": 0.306, "neural net": 0.305},
                     "next 21 days": {"VIX (market)": 0.412, "recent realized": 0.392, "HAR": 0.327,
                                      "market, debiased": 0.318, "neural net": 0.316, "HAR + VIX": 0.313}},
    # python -m optml.events fed / earnings  (mean bp per trade after costs, by period)
    "fading": {"Pre-Fed-meeting drift\n(bp per meeting)": [11.2, 57.1, 5.7],
               "Earnings-surprise drift, 20 days\n(bp per trade vs SPY)": [33.2, 42.1, 17.8]},
}



def new(w=8, h=4.5, ncols=1, sharey=False):
    fig, axes = plt.subplots(1, ncols, figsize=(w, h), sharey=sharey)
    for ax in np.atleast_1d(axes):
        style(ax)
    return fig, axes


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def subtitle(ax, text):
    ax.text(0, 1.02, text, transform=ax.transAxes, color=INK2, fontsize=10.5, va="bottom")


def save(fig, name, note=None):
    if note:
        fig.text(0.01, 0.01, note, color=INK2, fontsize=8.5, ha="left", va="bottom")
    OUT.mkdir(exist_ok=True)
    fig.tight_layout(rect=(0, 0.04 if note else 0, 1, 1))
    fig.savefig(OUT / name)
    plt.close(fig)
    print(f"  wrote figures/{name}")


def end_label(ax, x, y, text, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=10, color=INK)


def label_ends(ax, x, items, offset_days=30, fontsize=10):
    """Direct labels at the right end of lines, nudged apart so they never collide."""
    lo, hi = ax.get_ylim()
    gap, last = (hi - lo) * 0.06, -np.inf
    for v, text in sorted(items):
        y = max(v, last + gap)
        ax.annotate(text, (x, v), xytext=(x + pd.Timedelta(days=offset_days), y), va="center",
                    fontsize=fontsize, color=INK, annotation_clip=False)
        last = y


def year_axis(ax, start, end):
    ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in range(start, end + 1)])
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))


def bands(ax, val, test, end):
    """Shade validation and test periods so the reader sees what was never trained on."""
    ax.axvspan(pd.Timestamp(val[0]), pd.Timestamp(val[1]), color=BAND_VAL, zorder=0, lw=0)
    ax.axvspan(pd.Timestamp(test), pd.Timestamp(end), color=BAND_TEST, zorder=0, lw=0)
    y = ax.get_ylim()[1]
    ax.text(pd.Timestamp(val[0]), y, " validation", va="top", fontsize=9, color=INK2)
    ax.text(pd.Timestamp(test), y, " test (scored once)", va="top", fontsize=9, color=INK2)


def bar_end_labels(ax, bars, fmt, horizontal=False):
    for b in bars:
        v = b.get_width() if horizontal else b.get_height()
        if horizontal:
            ax.annotate(fmt.format(v), (v, b.get_y() + b.get_height() / 2), xytext=(4 if v >= 0 else -4, 0),
                        textcoords="offset points", va="center", ha="left" if v >= 0 else "right", fontsize=9.5)
        else:
            ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v), xytext=(0, 3 if v >= 0 else -3),
                        textcoords="offset points", ha="center", va="bottom" if v >= 0 else "top", fontsize=9.5)



def fig1_pricing():
    m = json.loads((MODEL_DIR / "metrics.json").read_text())
    seg = pd.DataFrame(m["test_segments_given_spot"]["ticker"]).T.sort_values("bs")
    fig, ax = new(8, 4.5)
    style(ax, grid="x")
    y = np.arange(len(seg))
    ax.barh(y + 0.2, seg["bs"], 0.36, color=LIGHT, label="Black-Scholes (IV unchanged)")
    b2 = ax.barh(y - 0.2, seg["nn"], 0.36, color=S1, label="Neural net")
    ax.set_yticks(y, seg.index)
    bar_end_labels(ax, b2, "${:.2f}", horizontal=True)
    ax.set_xlabel("Average pricing error per option, next day ($)")
    g, nv = m["test"]["given_spot"], m["test"]["no_view"]
    ax.set_title("Told tomorrow's stock price, the net prices options 6% better")
    subtitle(ax, f"Test Jul-Dec 2026, {g['neural net']['n']:,} options. Overall ${g['neural net']['mae_$']:.3f} vs "
                 f"${g['BS, IV frozen']['mae_$']:.3f} ({(g['neural net']['mae_$'] / g['BS, IV frozen']['mae_$'] - 1) * 100:+.0f}%). "
                 f"Without knowing it: ${nv['neural net']['mae_$']:.2f} vs ${nv['BS, IV frozen']['mae_$']:.2f}, no better.")
    ax.legend(loc="lower right")
    save(fig, "01_pricing_net_vs_black_scholes.png")


def fig2_picker():
    p = json.loads((MODEL_DIR / "picker_backtest.json").read_text())
    holds = ["1", "5", "10"]
    series = [("NN picks (only if pred > 0)", "Neural-net picks", S1), ("random 3", "Random options", GRAY),
              ("buy everything", "Every option", LIGHT)]
    fig, ax = new(8, 4.5)
    x = np.arange(len(holds))
    for i, (key, label, c) in enumerate(series):
        v = [p[h]["results"][key]["avg_trade_%"] for h in holds]
        b = ax.bar(x + (i - 1) * 0.26, v, 0.24, color=c, label=label)
        if i == 0:
            bar_end_labels(ax, b, "{:.1f}%")
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xticks(x, [f"Hold {h} day{'s' if h != '1' else ''}" for h in holds])
    ax.set_ylabel("Average return per trade (%)")
    ax.set_title("The auto-picker lost more than picking options at random")
    subtitle(ax, "Walk-forward backtest Apr 2025 - Dec 2026, 7 stocks, bought at the ask, sold at the bid")
    ax.legend(loc="lower left")
    save(fig, "02_picker_backtest.png")


def fig3_last_month():
    fig, axes = new(10, 4.5, ncols=2)
    for ax, hold in zip(axes, (1, 5)):
        for name, label, c in [("model", "Model's pick (7 stocks)", S1), ("trend", "SPY with the trend", S2)]:
            t = pd.read_csv(DATA_DIR / f"sim_{name}_hold{hold}.csv", parse_dates=["date"]).dropna(subset=["pnl"])
            cum = t.sort_values("date").set_index("date")["pnl"].cumsum()
            ax.step(cum.index, cum.values, where="post", color=c, lw=2)
            ax.plot(cum.index, cum.values, "o", color=c, ms=4.5, mec="white", mew=1)
            v = cum.values[-1]
            end_label(ax, cum.index[-1], v, f"{label}\n{'+' if v >= 0 else '-'}${abs(v):,.0f}")
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.set_title(f"Hold {hold} day{'s' if hold > 1 else ''}", fontsize=13, pad=8)
        ax.set_xlim(right=ax.get_xlim()[1] + 9)
        ax.xaxis.set_major_locator(matplotlib.dates.WeekdayLocator(byweekday=0))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %d"))
    axes[0].set_ylabel("Cumulative profit, 1 contract per trade ($)")
    fig.suptitle("One option trade a day for a month: a win at 1 day rested on two trades", x=0.01, ha="left",
                 fontsize=15, fontweight="bold")
    save(fig, "03_last_month_simulation.png",
         note="Entries Nov 9 - Dec 8, 2026; buy at ask, sell at bid, $0.65 commission each way. Trades with no exit price are left out.")


def fig4_signal():
    r = RESULTS["signal_daily"]
    fig, axes = new(10, 4.5, ncols=2, sharey=True)
    for ax, (h, vals) in zip(axes, r.items()):
        names = list(vals)
        b = ax.bar(names, vals.values(), 0.6, color=[S1] + [LIGHT] * (len(names) - 1))
        bar_end_labels(ax, b, "{:.1f}%")
        ax.axhline(50, color=INK2, lw=0.8)
        if ax is axes[-1]:
            ax.text(len(names) - 0.45, 50, "coin\nflip", ha="left", va="center", fontsize=9, color=INK2, clip_on=False)
        ax.set_ylim(45, 62)
        ax.set_title(f"SPY direction, {h}", fontsize=13, pad=8)
        ax.set_xticks(range(len(names)), [n.replace(" ", "\n", 1) for n in names], fontsize=9.5)
    axes[0].set_ylabel("Right on test days 2020-2026 (%)")
    fig.suptitle("Predicting SPY's direction: no better than 'always up'", x=0.01, ha="left", fontsize=15,
                 fontweight="bold")
    save(fig, "04_direction_signal.png", note="Trained on 1993-2013, model chosen on 2013-2020. Source: python -m optml.signal --freq 1d")


def fig5_daytrade():
    import itertools
    from . import daytrade as dt
    D_all = dt.days(dt.load("SPY"))
    curves = {}
    for name, (fn, grid) in dt.RULES.items():
        runs = {}
        for v in itertools.product(*grid.values()):
            kw = dict(zip(grid, v))
            runs[str(kw)] = dt.daily(D_all, fn, kw)
        best = max(runs, key=lambda k: np.nan_to_num(dt.summary(dt.parts(runs[k])[0])["sharpe"], nan=-9))
        curves[name] = runs[best]["pnl"].cumsum() / 100
    ref = pd.Series([(D["c"][-1] / D["o"][0] - 1) * 1e4 - dt.COST_BPS for D in D_all],
                    index=[D["day"] for D in D_all]).cumsum() / 100
    fig, ax = new(10, 5)
    colors = [S1, S2, S3, S5]
    for c, col in zip(curves.values(), colors):
        ax.plot(c.index, c.values, color=col, lw=1.8)
    ax.plot(ref.index, ref.values, color=GRAY, lw=1.5)
    ax.axhline(0, color=AXIS, lw=0.8)
    bands(ax, ("2022-01-01", "2023-12-31"), "2024-01-01", ref.index[-1])
    label_ends(ax, ref.index[-1], [(c.iloc[-1], f"{n[0].upper() + n[1:]} {c.iloc[-1]:+.0f}%") for n, c in curves.items()]
               + [(ref.iloc[-1], f"Buy at open, sell at close {ref.iloc[-1]:+.0f}%")], fontsize=9.5)
    year_axis(ax, 2016, 2026)
    ax.set_xlim(right=ref.index[-1] + pd.Timedelta(days=10))
    ax.set_ylabel("Cumulative return on SPY, after costs (%)")
    ax.set_title("Classic day-trading rules on 11 years of SPY minute data: all lost money in the test years")
    subtitle(ax, "Each rule's settings chosen on 2016-2021 only; 1.5 bp cost per trade")
    save(fig, "05_daytrading_rules.png")


def fig6_vol_premium():
    from .volforecast import dataset
    f = dataset()
    iv, rv = np.exp(f["lvix"]) * 100, np.exp(f["y21"]) * 100
    fig, ax = new(10, 4.8)
    ax.plot(iv.index, iv.values, color=S1, lw=1.4)
    ax.plot(rv.index, rv.values, color=S2, lw=1.4)
    rv_ok = rv.dropna()
    ax.set_ylim(0, 85)
    label_ends(ax, iv.index[-1], [(iv.iloc[-1], "VIX (priced in)"), (rv_ok.iloc[-1], "SPY actually moved")])
    year_axis(ax, 2016, 2026)
    ax.set_xlim(right=iv.index[-1] + pd.Timedelta(days=10))
    d = (iv - rv).dropna()
    ax.set_ylabel("Volatility, annualized (%)")
    ax.set_title("Options usually price in bigger moves than happen, except in crashes")
    subtitle(ax, f"SPY, 2016-2026: implied above the next month's realized on {(d > 0).mean():.0%} of days, "
                 f"by {d.median():.1f} points typically; the spikes are COVID 2020, 2022, April 2025")
    save(fig, "06_volatility_premium.png", note="Realized volatility from 5-minute SPY returns (Alpaca) plus overnight gaps, next 21 trading days.")


def fig7_volsell():
    from .volsell import spy_daily
    fig, ax = new(10, 5)
    ends = []
    for name, label, c in [("strangle", "Short strangle", S1), ("condor", "Iron condor", S3)]:
        t = pd.read_csv(DATA_DIR / f"volsell_{name}.csv", parse_dates=["entry", "exit"])
        acct = (1 + 0.10 * t.groupby("exit")["ret_%"].sum() / 100).cumprod() * 100
        acct = pd.concat([pd.Series([100.0], index=[t["entry"].min()]), acct])
        ax.plot(acct.index, acct.values, color=c, lw=1.8, drawstyle="steps-post")
        ends.append((acct.iloc[-1], f"{label} {acct.iloc[-1] - 100:+.0f}%"))
    s = spy_daily().set_index("date")["spot"]
    s = s[s.index >= "2019-02-08"]
    spy = s / s.iloc[0] * 100
    ax.plot(spy.index, spy.values, color=GRAY, lw=1.4)
    ends.append((spy.iloc[-1], f"Just hold SPY {spy.iloc[-1] - 100:+.0f}%"))
    ax.axhline(100, color=AXIS, lw=0.8)
    bands(ax, ("2022-01-01", "2023-12-31"), "2024-01-01", spy.index[-1])
    label_ends(ax, spy.index[-1], ends)
    year_axis(ax, 2019, 2026)
    ax.set_xlim(right=spy.index[-1] + pd.Timedelta(days=10))
    ax.set_ylabel("Account value, start = 100")
    ax.set_title("Selling SPY volatility made money in every period, but trailed just holding SPY")
    subtitle(ax, "One new 16-delta position a week (10% of the account each), stop at 2x credit, sold at bid / bought at ask")
    save(fig, "07_selling_volatility.png",
         note="Counts closed trades only, so drawdowns inside a trade are not shown. SPY is price only (no dividends).")


def fig8_forecast():
    r = RESULTS["vol_forecast"]
    fig, axes = new(10, 4.6, ncols=2)
    for ax, (h, vals) in zip(axes, r.items()):
        style(ax, grid="x")
        s = pd.Series(vals).sort_values(ascending=False)
        colors = [S1 if k == "neural net" else LIGHT for k in s.index]
        b = ax.barh(s.index, s.values, 0.6, color=colors)
        bar_end_labels(ax, b, "{:.3f}", horizontal=True)
        ax.set_xlim(0, 0.47)
        ax.set_title(f"SPY volatility, {h}", fontsize=13, pad=8)
        ax.set_xlabel("Forecast error, test 2024-2026 (lower is better)")
    fig.suptitle("Volatility is predictable: the net beats the market's VIX, but ties simple formulas",
                 x=0.01, ha="left", fontsize=15, fontweight="bold")
    save(fig, "08_volatility_forecaster.png",
         note="Error = RMSE of log volatility. 'Debiased' removes VIX's average over-estimate (the volatility premium). Source: python -m optml.volforecast")


def fig9_filter():
    t = pd.read_csv(DATA_DIR / "volforecast_strangle.csv", parse_dates=["entry"])
    t["ratio"] = t["forecast"] / t["atm_iv"]
    t["period"] = np.where(t["entry"] <= "2021-12-31", "Train\n2019-21", np.where(t["entry"] <= "2023-12-31", "Validation\n2022-23", "Test\n2024-26"))
    order = ["Train\n2019-21", "Validation\n2022-23", "Test\n2024-26"]
    fig, axes = new(11, 4.6, ncols=2)
    ax = axes[0]
    x = np.arange(3)
    allv = [t.loc[t["period"] == p, "ret_%"].mean() for p in order]
    filt = [t.loc[(t["period"] == p) & (t["ratio"] < 0.8), "ret_%"].mean() for p in order]
    b1 = ax.bar(x - 0.2, allv, 0.36, color=LIGHT, label="Every week")
    b2 = ax.bar(x + 0.2, filt, 0.36, color=S1, label="Only when options look expensive")
    bar_end_labels(ax, b1, "{:+.2f}%")
    bar_end_labels(ax, b2, "{:+.2f}%")
    ax.set_xticks(x, order)
    ax.set_ylabel("Average return per trade on capital (%)")
    ax.set_title("Filtered strangle: better in every period...", fontsize=13, pad=8)
    ax.set_ylim(0, max(allv + filt) * 1.45)
    ax.legend(loc="upper left", ncol=2)
    ax = axes[1]
    te = t[t["period"] == order[2]]
    ms = [0, 0.05, 0.10, 0.15, 0.20]
    v = [te.loc[te["ratio"] < 1 - m, "ret_%"].mean() for m in ms]
    n = [(te["ratio"] < 1 - m).sum() for m in ms]
    b = ax.bar([f"{int(m * 100)}%" for m in ms], v, 0.6, color=[LIGHT] * 4 + [S1])
    for bar, k in zip(b, n):
        ax.annotate(f"{bar.get_height():+.2f}%\n{k} trades", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(v) * 1.35)
    ax.set_xlabel("Required gap between option price and forecast")
    ax.set_title("...but in the test years only the 20% setting works", fontsize=13, pad=8)
    fig.suptitle("Using the forecast to time volatility selling: a fragile result", x=0.01, ha="left",
                 fontsize=15, fontweight="bold")
    save(fig, "09_volatility_filter.png",
         note="Sell only if forecast < implied vol x (1 - gap); gap chosen on 2019-2021. Forecasts from models refit each year on earlier data only.")


def fig10_fading():
    r = RESULTS["fading"]
    fig, axes = new(10, 4.5, ncols=2)
    labels = ["Train", "Validation", "Test"]
    spans = [["2016-21", "2022-23", "2024-26"], ["2005-16", "2017-20", "2021-26"]]
    for ax, (name, vals), sp in zip(axes, r.items(), spans):
        b = ax.bar([f"{a}\n{s}" for a, s in zip(labels, sp)], vals, 0.6, color=[LIGHT, LIGHT, S1])
        bar_end_labels(ax, b, "{:+.1f}")
        ax.set_title(name, fontsize=12.5, pad=8)
        ax.set_ylim(0, max(vals) * 1.25)
    axes[0].axhline(5.8, color=INK2, lw=0.8)
    axes[0].text(2.4, 5.8, "ordinary\nday", ha="left", va="center", fontsize=9, color=INK2, clip_on=False)
    fig.suptitle("Published market effects that faded once people knew about them", x=0.01, ha="left",
                 fontsize=15, fontweight="bold")
    save(fig, "10_edges_that_faded.png", note="After costs. Source: python -m optml.events fed / earnings")


def fig11_scorecard():
    rows = [
        ("Option pricing net (given tomorrow's price)", "6% lower pricing error than Black-Scholes", "WORKS"),
        ("Auto option picker", "-6.0% per trade (random -3.0%)", "FAIL"),
        ("Same models on unseen stock (AMD)", "Pricing +2%, picks no better than random", "FAIL"),
        ("ML direction signal, daily", "54.1% vs 54.7% for 'always up'", "FAIL"),
        ("Day-trading rules (4)", "All lost money in 2024-26", "FAIL"),
        ("News sentiment (FinBERT)", "49.6% right, hour ahead", "FAIL"),
        ("Fed meetings / earnings surprises", "Edges faded to noise", "FAIL"),
        ("Selling volatility (strangle)", "+0.64% per trade, t 0.8; profitable every period", "WEAK"),
        ("Volatility forecaster", "Beats VIX, ties simple formulas", "TIE"),
        ("Vol selling + forecast filter", "+2.57% per trade, t 3.5, only at one setting", "FRAGILE"),
    ]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.axis("off")
    ax.set_title("Scorecard: every approach, judged on test data it never trained on")
    y0, dy = 0.92, 0.088
    ax.text(0.0, y0 + 0.05, "Approach", fontsize=10.5, color=INK2, transform=ax.transAxes)
    ax.text(0.47, y0 + 0.05, "Test result", fontsize=10.5, color=INK2, transform=ax.transAxes)
    ax.text(0.9, y0 + 0.05, "Verdict", fontsize=10.5, color=INK2, transform=ax.transAxes)
    status = {"WORKS": (GOOD, "✓ Works"), "FAIL": (BAD, "✕ Fail"), "WEAK": (S4, "~ Weak"),
              "TIE": (GRAY, "= Tie"), "FRAGILE": (S4, "~ Fragile")}
    for i, (a, r, v) in enumerate(rows):
        y = y0 - i * dy
        ax.plot([0, 1], [y + dy / 2, y + dy / 2], color=GRID, lw=0.8, transform=ax.transAxes)
        ax.text(0.0, y, a, fontsize=11, va="center", transform=ax.transAxes)
        ax.text(0.47, y, r, fontsize=10.5, va="center", color=INK2, transform=ax.transAxes)
        c, lab = status[v]
        ax.scatter([0.9], [y], s=60, color=c, transform=ax.transAxes, clip_on=False)
        ax.text(0.915, y, lab, fontsize=10.5, va="center", transform=ax.transAxes)
    save(fig, "11_scorecard.png")


FIGS = {1: fig1_pricing, 2: fig2_picker, 3: fig3_last_month, 4: fig4_signal, 5: fig5_daytrade,
        6: fig6_vol_premium, 7: fig7_volsell, 8: fig8_forecast, 9: fig9_filter, 10: fig10_fading,
        11: fig11_scorecard}


def main() -> None:
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("--only", type=int, nargs="+")
    a = p.parse_args()
    for k in a.only or FIGS:
        print(f"figure {k}: {FIGS[k].__name__}")
        FIGS[k]()


if __name__ == "__main__":
    run(main)
