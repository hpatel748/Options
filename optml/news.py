"""News headlines (Alpaca, from 2026-04-29) scored -1 / 0 / +1 with FinBERT.

    python -m optml.news download        # all headlines, cached per day in data/raw/news/
    python -m optml.news score           # FinBERT sentiment -> data/processed/news_scored.parquet
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

from .alpaca import keys
from .config import PROCESSED_DIR, RAW_DIR, TZ
from .cli import run

URL = "https://data.alpaca.markets/v1beta1/news"
NEWS_DIR = RAW_DIR / "news"
FIRST_DAY = "2026-04-29"


_last = [0.0]


def _throttle(gap: float = 0.32) -> None:
    """Stay under Alpaca's free limit of 200 requests a minute."""
    wait = _last[0] + gap - time.time()
    if wait > 0:
        time.sleep(wait)
    _last[0] = time.time()


def fetch_day(day: pd.Timestamp, head: dict) -> pd.DataFrame:
    rows, token = [], None
    start, end = day.strftime("%Y-%m-%dT00:00:00Z"), (day + pd.Timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z")
    while True:
        for attempt in range(6):
            _throttle()
            r = requests.get(URL, headers=head, timeout=60, params={
                "start": start, "end": end, "limit": 50, "sort": "asc", "page_token": token})
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            break
        js = r.json()
        rows += [{"id": x["id"], "time": x["created_at"], "headline": x["headline"], "summary": x.get("summary", ""),
                  "symbols": ",".join(x.get("symbols", [])), "source": x.get("source", "")} for x in js.get("news", [])]
        token = js.get("next_page_token")
        if not token:
            break
    return pd.DataFrame(rows, columns=["id", "time", "headline", "summary", "symbols", "source"])


def download(workers: int = 1) -> None:
    NEWS_DIR.mkdir(parents=True, exist_ok=True)
    head = keys()
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    days = pd.date_range(FIRST_DAY, today)
    # Days before today are complete once saved; always refresh the last two.
    todo = [d for d in days if not (NEWS_DIR / f"{d:%Y-%m-%d}.parquet").exists() or d >= today - pd.Timedelta(days=1)]

    def work(d):
        fetch_day(d, head).to_parquet(NEWS_DIR / f"{d:%Y-%m-%d}.parquet", index=False)

    with ThreadPoolExecutor(workers) as ex:
        list(tqdm(ex.map(work, todo), total=len(todo), desc="news days"))


def load_raw() -> pd.DataFrame:
    df = pd.concat([pd.read_parquet(f) for f in sorted(NEWS_DIR.glob("*.parquet"))], ignore_index=True)
    df = df.drop_duplicates("id")
    df["time"] = pd.to_datetime(df["time"], utc=True).dt.tz_convert(TZ).dt.tz_localize(None)
    return df.sort_values("time").reset_index(drop=True)


def finbert(texts: list[str], batch: int = 256) -> np.ndarray:
    """P(positive) - P(negative) and the -1/0/+1 label for each text."""
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer, BertConfig, BertForSequenceClassification
    name = "ProsusAI/finbert"
    tok = AutoTokenizer.from_pretrained(name)
    # from_pretrained crashes on Python 3.15 here; build the network and load the weights by hand.
    model = BertForSequenceClassification(BertConfig.from_pretrained(name))
    state = torch.load(hf_hub_download(name, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev).eval().half() if dev == "cuda" else model.eval()
    labels = {v.lower(): k for k, v in model.config.id2label.items()}
    out = []
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch), desc="FinBERT"):
            enc = tok(texts[i:i + batch], padding=True, truncation=True, max_length=64, return_tensors="pt").to(dev)
            p = torch.softmax(model(**enc).logits.float(), -1).cpu().numpy()
            out.append(p[:, [labels["positive"], labels["neutral"], labels["negative"]]])
    return np.concatenate(out)


def score() -> pd.DataFrame:
    df = load_raw()
    p = finbert(df["headline"].fillna("").tolist())
    df["p_pos"], df["p_neu"], df["p_neg"] = p[:, 0], p[:, 1], p[:, 2]
    df["score"] = df["p_pos"] - df["p_neg"]
    df["label"] = np.select([p.argmax(1) == 0, p.argmax(1) == 2], [1, -1], 0)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED_DIR / "news_scored.parquet", index=False)
    print(f"{len(df):,} headlines {df['time'].min()} .. {df['time'].max()}; labels "
          f"{df['label'].value_counts(normalize=True).round(3).to_dict()}")
    return df


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["download", "score"])
    a = p.parse_args()
    download() if a.cmd == "download" else score()


if __name__ == "__main__":
    run(main)
