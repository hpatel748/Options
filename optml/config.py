"""Project-wide settings: tickers, date range and data paths."""
from pathlib import Path

TICKERS = ["SPY", "AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "META"]  # DoltHub has no QQQ/IWM

# DoltHub has snapshots on every trading day from mid-Sept 2024 (before that: Mon/Wed/Fri only;
# 2019 is weekly). We use only the daily period.
START_DATE = "2024-09-16"

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CHAIN_DIR = RAW_DIR / "chains"          # one csv.gz per ticker per day
UNDERLYING_DIR = RAW_DIR / "underlying" # one parquet per ticker + rates
PROCESSED_DIR = DATA_DIR / "processed"
MINUTE_DIR = RAW_DIR / "minute"
MODEL_DIR = ROOT / "models"

TZ = "America/New_York"
COMMISSION = 0.65   # $ per option contract, each way
COST_BPS = 1.5      # round trip in SPY terms: ~$0.03 spread on a 0.5-delta option + commissions
