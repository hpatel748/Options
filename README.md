# Options

A neural network that predicts **tomorrow's option prices for a given stock move**, for SPY and six large US stocks.

## How it works

An option's next-day price change has three parts:

```
mid_next - mid  =  time decay          (Black-Scholes, known)
                +  stock-move effect   (Black-Scholes, given the stock's move)
                +  implied-vol change  <- the neural network
```

The stock's daily direction is essentially unpredictable, so the network doesn't try to learn it. Instead it predicts **how each option's implied volatility will change for a given stock move**. That captures *spot-vol dynamics*: IV jumps when the market sells off, and each strike slides along the skew. The price then follows from Black-Scholes:

- **Given a stock price** (`--spot 700` or `--move -2`): price the option at that scenario.
- **No view** (default): average over a zero-drift one-day move at recent realized volatility.

The model is an ensemble of 5 residual MLPs (PyTorch, trained on GPU). Its inputs are moneyness, time to expiry, IV, Greeks, spread, recent returns and realized vol, the ATM IV regime, skew, earnings dates, rates, and the return scenario.

## Results (7 stocks; trained Oct 2024–Dec 2025, validated H1 2026)

Mean absolute error of the predicted next-day mid, test period Jul–Dec 2026 (80,835 option-days):

| | Given the next-day stock price | No view on the stock |
|---|---|---|
| Price unchanged | — | $3.725 |
| Black-Scholes, IV frozen | $0.778 | $3.738 |
| **Neural net** | **$0.728 (−6%)** | $3.740 (no improvement) |

- Given the stock price, the network beats Black-Scholes on 6 of 7 stocks (TSLA is a tie) and for calls, puts, every expiry bucket and every moneyness bucket.
- With no view it adds nothing: the error is dominated by the stock's own move.
- The feature set (`chain`: base + skew, term structure, earnings) was chosen on validation data only.
- **The test period is not pristine.** No network was fitted to it, but its SPY results were viewed repeatedly during earlier design work. A clean check needs data from after 2026-12-08.

## Which option to buy?

### 1. Without a view: no edge (`optml/picker.py`)

Walk-forward backtest, Apr 2025–Dec 2026: retrained monthly on past data only, buying 3 options a day at the ask and selling at the bid. The pass rule was fixed before the 7-stock run: profitable, t > 2 on two measures, better than random and better than a cheap-volatility rule. **All three holding periods failed.**

| Hold | NN picks, avg / median trade | Random 3 | Buy everything |
|---|---|---|---|
| 1 day | −6.0% / −11.2% | −3.0% | −3.3% |
| 5 days | −6.8% / −24.9% | −3.7% | −3.8% |
| 10 days | −24.1% / −57.5% | −7.3% | −6.9% |

### 2. With your view on the stock (`optml/view.py`)

Backtest on SPY, Jul–Dec 2026, 5-day hold. Views are built from SPY's *actual* move, so this shows which option suits a view, **not** profit you should expect:

| | Direction right: avg / median / win | Right but imprecise: avg / median / win |
|---|---|---|
| **At-the-money option on your side, 3–6 weeks out** | +35% / +23% / 72% | +23% / +4% / 55% |
| Risk-adjusted top 3 | +25% / +16% / 80% | +6% / +5% / 60% |
| Highest expected return top 3 | +50% / +6% / 54% | +43% / −6% / 45% |

`pick` recommends the at-the-money option. Ranking with the network or with plain Black-Scholes gives nearly the same results. The model's expected returns are far too optimistic.

### 3. On a stock the networks never saw (`optml/unseen.py`)

AMD, with no AMD data in training. A `--ticker` outside the original 7 uses the average stock embedding.

| Test | Result |
|---|---|
| Pricing given the stock price (Jul-Dec 2026) | NN $1.293 vs Black-Scholes $1.320 (-2.1%, t 0.6: not distinguishable from zero) |
| Picker top pick, 1-day hold (Apr 2025-Dec 2026) | avg -0.3%, median -4.2%; random -2.0% (difference t 0.8) |
| Picker top pick, 5-day hold | avg +16.4%, median -7.6%; random +4.0% (difference t 1.1). A few big winners; the bottom-ranked options also averaged +8.9% |
| View tool, 5 days, direction right | at-the-money option: median +29.9%, 75% win; a random option on the same side did as well |

No reliable edge over random. `optml/simulate.py` replays a recent month in dollars, one trade a day;
a month is far too short to judge a strategy.

### 4. Predicting direction instead (`optml/signal.py`, `optml/daytrade.py`)

Before picking calls or puts, can SPY's direction be predicted at all? Time split, settings chosen
on train/validation, test scored once, pass rules fixed in advance. **Nothing passed.**

| Test | Test period | Result |
|---|---|---|
| ML direction signal, next 1 / 5 days (daily bars since 1993) | 2020-2026 | 54.1% / 57.8% right; "always up" 54.7% / 59.7% |
| ML direction signal, next 5 / 15 / 30 min (Yahoo, 21 days) | 1 week | 52-57%, not significant (too little data) |
| Opening-range breakout (Alpaca 1-min bars since 2016) | 2024-2026 | -1.4 bp per trade after costs |
| Gap fade / go | 2024-2026 | -4.3 bp per trade (made money 2016-2021 only) |
| VWAP reversion | 2024-2026 | -1.3 bp per trade |
| Intraday momentum, last 30 min (published 2018) | 2024-2026 | -3.9 bp per trade, the opposite of the paper |

Costs: 1.5 bp of SPY per round trip (rough near-the-money option cost in stock terms).

### 5. Selling volatility (`optml/volsell.py`)

One new SPY position a week, ~35 days to expiry, sell at the bid / buy at the ask, $0.65 per leg,
settings chosen on 2019-2021 only. Return per trade is on capital (condor: its max loss; strangle:
20% of notional). The account column puts 10% of the account into each weekly position.

| Short 16-delta strangle, 2x-credit stop, hold to expiry | train 2019-21 | val 2022-23 | test 2024-26 |
|---|---|---|---|
| Win rate | 81% | 77% | 77% |
| Avg per trade | +1.84% (t 3.6) | +1.67% (t 2.2) | +0.64% (t 0.8) |
| Account per year | +9.7% | +8.7% | +3.2% |
| SPY itself per year | +21.2% | -0.3% | +14.7% |

Iron condor (same settings): +2.5% / +2.8% / +1.2% per trade, t 1.5 / 1.4 / 0.7. **Both FAIL** the
pre-set test (t > 2.3). The premium was clearly there in 2019-2023 (including COVID and 2022) but the
April 2025 and late-2026 sell-offs took most of it in the test years. Worst strangle trade: -44% of
capital (entered 23 Mar 2020). Account drawdowns count only closed trades, so they are understated.

### 6. News, the Fed and earnings (`optml/news.py`, `optml/newstest.py`, `optml/events.py`)

Headlines scored -1/0/+1 by FinBERT (run on the GPU); same rules as before (time split, settings on
train/validation, test scored once, pass rules fixed in advance). **Nothing passed.**

| Test | Test period | Result |
|---|---|---|
| Headline sentiment, previous hour -> SPY next hour (317k Alpaca headlines) | Oct 16 - Dec 11, 2026 | 49.6% right (238 hours) |
| Overnight headline sentiment -> SPY open to close | same | 46.2% right (39 days) |
| Pre-FOMC drift (2 pm day before -> 2 pm) | 2024-2026 | +5.7 bp, same as an ordinary day (+5.8); it was +57 bp in 2022-23 |
| Fed decision: cut = long, hike = short | 2024-2026 | -41 bp to the close (8 decisions) |
| Fed statement tone (FinBERT) | 2024-2026 | +18 bp, t 1.2; FinBERT also misreads Fed language |
| Earnings surprise, 20-day drift vs SPY (50 stocks) | 2021-2026 | +18 bp, t 0.9 (was +33 bp in 2005-16, +42 bp in 2017-20) |

Alpaca's free news only starts on 2026-04-29, so the headline tests are short.

### 7. Forecasting volatility instead of direction (`optml/volforecast.py`)

Daily realized vol from 5-minute SPY returns (Alpaca, 2016 on); test 2024-2026, scored once.

| Error on log vol, test | next 5 days | next 21 days |
|---|---|---|
| VIX9D / VIX (the market) | 0.402 | 0.412 |
| VIX minus its average over-estimate | 0.310 | 0.318 |
| HAR (last day / week / month) | 0.342 | 0.327 |
| HAR + VIX | 0.306 | **0.313** |
| Neural net | **0.305** | 0.316 |

The net (and the simple HAR + VIX regression) beat raw VIX, but only because VIX includes the volatility
premium (it averaged 3-3.5 points too high). Against VIX corrected for that, the net is a tie.

Using the forecast to time vol selling (sell only if forecast < implied vol x 0.8, margin chosen on
train): strangle test +2.57% per trade (t 3.5, 32 trades) vs +0.64% unfiltered - formally a PASS -
but **not robust**: margins 0 / 0.05 / 0.10 / 0.15 gave +0.55 / +0.75 / +0.35 / +0.55% (t < 1), and
the worst trade (21 Apr 2025, -31%) was skipped by a hair (forecast / implied = 0.81). The condor
version failed (t 1.0). The test years had also been looked at in section 5. Treat as unproven.

## Usage

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # Windows; use .venv/bin on macOS/Linux
# For GPU: pip install torch --index-url https://download.pytorch.org/whl/cu130

python -m optml.download                    # all 7 tickers, resumable, several hours
python -m optml.build                       # -> data/processed/dataset.parquet
python -m optml.train                       # -> models/option_net.pt + models/metrics.json

python -m optml.predict --ticker NVDA --move 3        # next-day prices if NVDA rises 3%
python -m optml.view pick --ticker SPY --move 2 --days 5
python -m optml.view backtest --days 5
python -m optml.picker backtest                       # slow: about 30 min on a GPU
python -m optml.simulate                              # last month, one trade a day, in dollars

# Direction tests
python -m optml.signal --freq 1d                      # or --freq 1m
python -m optml.alpaca --symbol SPY                   # 1-min bars; needs free keys in .env
python -m optml.daytrade
python -m optml.volsell                               # needs SPY chains from 2019
python -m optml.news download && python -m optml.news score && python -m optml.newstest
python -m optml.events fed                            # and: python -m optml.events earnings
python -m optml.volforecast                           # needs Alpaca minute bars and SPY chains

# A stock kept out of training
python -m optml.download --tickers AMD
python -m optml.build --tickers AMD --out unseen_AMD.parquet
python -m optml.unseen --ticker AMD
python -m optml.simulate --ticker AMD --max-day-spread 0.15
python -m optml.view pick --ticker AMD --move 3 --days 5
```

## Data

| Source | What |
|---|---|
| [DoltHub `post-no-preference/options`](https://www.dolthub.com/repositories/post-no-preference/options) | Free end-of-day option chains. SPY, AAPL, MSFT, NVDA, TSLA, AMZN, META (no QQQ or IWM) |
| Yahoo Finance (`yfinance`) | Stock prices (converted to as-traded), T-bill rate, VIX term structure, earnings dates |

- Daily snapshots exist only **from mid-September 2024**, so that is where the data starts.
- **Stale quotes are removed.** On 235 stock-days (about 6%) the option quotes disagreed with the stock's close by more than 1% (put-call parity). Leaving them in creates fake profits and roughly doubled Black-Scholes' measured error.
- Many contracts are not quoted every day. Missing next-day prices are interpolated across strikes; missing backtest exits are estimated from that day's other quotes (`surface.py`). Hiding whole expiries gave a median error of 0.9% and about +1% average bias (SPY and AAPL).

## Limitations

- No dividends or early exercise in the Black-Scholes model. Deep in-the-money options are the least reliable.
- About 15 months of training data, and the stocks are all large US tech plus SPY, so they move together.
- End-of-day data only. Research tool, not trading advice.

## Layout

```
optml/
  config.py      tickers, dates, paths
  dolthub.py     option-chain downloader (resumable)
  underlying.py  stock prices + risk-free rate (split-corrected)
  download.py    CLI: download everything
  build.py       raw -> dataset (features, next-day targets, interpolation)
  features.py    feature engineering, target (IV change), time split
  baselines.py   Black-Scholes pricing, IV inversion, baselines
  model.py       residual MLP
  train.py       training, ensemble, evaluation
  surface.py     prices unquoted contracts from the same day's other quotes
  picker.py      no-view option picker + walk-forward backtest (failed)
  view.py        option picker for a given stock view + backtest
  simulate.py    one trade a day over a recent period, in dollars
  unseen.py      pricing + picker tests on a stock kept out of training
  signal.py      ML direction signal (daily / minute) with a strict time split
  alpaca.py      1-minute bars from Alpaca (keys in .env)
  daytrade.py    backtest of classic day-trading rules
  volsell.py     backtest of selling SPY strangles / iron condors
  news.py        Alpaca headlines + FinBERT sentiment
  newstest.py    does headline sentiment predict SPY?
  events.py      Fed meetings and earnings surprises
  volforecast.py SPY volatility forecaster (HAR + neural net) and vol-selling filter
  live.py        picks checked against live Yahoo quotes, paper-trade log
  predict.py     CLI: next-day predictions with optional stock scenario
```
