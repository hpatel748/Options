"""Download all raw data.

    python -m optml.download                     # everything, all tickers
    python -m optml.download --tickers AAPL --start 2025-01-01
    python -m optml.download --skip-chains       # only prices + rates
"""
import argparse

from . import dolthub, underlying
from .config import START_DATE, TICKERS


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tickers", nargs="+", default=TICKERS)
    p.add_argument("--start", default=START_DATE)
    p.add_argument("--end", default=None, help="inclusive, YYYY-MM-DD (default: today)")
    p.add_argument("--workers", type=int, default=4, help="parallel DoltHub requests")
    p.add_argument("--skip-chains", action="store_true")
    p.add_argument("--skip-underlying", action="store_true")
    args = p.parse_args()

    if not args.skip_underlying:
        underlying.download_underlyings(args.tickers, args.start, args.end)
    if not args.skip_chains:
        dolthub.download_all(args.tickers, args.start, args.end, workers=args.workers)


if __name__ == "__main__":
    main()
