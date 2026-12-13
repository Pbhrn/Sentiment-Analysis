"""
scripts/fetch_data.py
ดึงชุดข้อมูลตัวอย่างจริงเพื่อใช้เป็นหลักฐานการเข้าถึงข้อมูลและการทดลองเบื้องต้น:
1. Financial PhraseBank (Malo et al., 2014) จาก Hugging Face
2. ข่าวและราคาหุ้นตัวอย่างจาก Yahoo Finance (yfinance)
"""
from pathlib import Path
import sys
import zipfile
import io
import pandas as pd
import requests
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from news_fetcher import fetch_news_yfinance, time_decay_weights  # noqa: E402

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

FPB_ZIP_URL = (
    "https://huggingface.co/datasets/takala/financial_phrasebank/"
    "resolve/main/data/FinancialPhraseBank-v1.0.zip"
)


def fetch_financial_phrasebank() -> dict[str, int]:
    """ดาวน์โหลดและแตกไฟล์ FinancialPhraseBank-v1.0.zip เป็น CSV"""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_DIR / "FinancialPhraseBank-v1.0.zip"

    print(f"Downloading Financial PhraseBank from {FPB_ZIP_URL} ...")
    resp = requests.get(FPB_ZIP_URL, timeout=60)
    resp.raise_for_status()
    zip_path.write_bytes(resp.content)

    counts = {}
    target_files = {
        "Sentences_50Agree.txt": "fpb_50agree.csv",
        "Sentences_AllAgree.txt": "fpb_allagree.csv",
    }

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        for member in zf.namelist():
            fname = Path(member).name
            if fname in target_files:
                rows = []
                raw_text = zf.read(member).decode("latin-1")
                for line in raw_text.splitlines():
                    line = line.strip()
                    if not line or "@" not in line:
                        continue
                    sentence, label = line.rsplit("@", 1)
                    rows.append({"sentence": sentence.strip(), "label": label.strip().lower()})
                df = pd.DataFrame(rows)
                out_csv = DATA_DIR / target_files[fname]
                df.to_csv(out_csv, index=False, encoding="utf-8-sig")
                counts[target_files[fname]] = len(df)
                print(f"Saved {out_csv.name}: {len(df)} rows | distribution: {df['label'].value_counts().to_dict()}")

    return counts


def fetch_yfinance_samples(tickers: list[str] = None) -> tuple[int, int]:
    """ดึงข่าวและราคาหุ้นตัวอย่างจาก Yahoo Finance"""
    if tickers is None:
        tickers = ["AAPL", "NVDA", "MSFT"]

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    news_rows = []
    price_rows = []

    for ticker in tickers:
        articles = fetch_news_yfinance(ticker, max_articles=15)
        weights = time_decay_weights(articles, half_life_days=3.0)
        for art, w in zip(articles, weights):
            news_rows.append({
                "ticker": ticker,
                "published_at": art.published_at.isoformat(),
                "source": art.source,
                "title": art.title,
                "description": art.description,
                "full_text": art.full_text,
                "time_decay_weight": round(w, 4),
                "url": art.url,
            })

        hist = yf.Ticker(ticker).history(period="1mo")
        if not hist.empty:
            hist = hist.reset_index()
            hist["ticker"] = ticker
            price_rows.append(hist[["ticker", "Date", "Open", "High", "Low", "Close", "Volume"]])

    news_df = pd.DataFrame(news_rows)
    news_csv = DATA_DIR / "sample_yfinance_news.csv"
    news_df.to_csv(news_csv, index=False, encoding="utf-8-sig")

    prices_df = pd.concat(price_rows, ignore_index=True) if price_rows else pd.DataFrame()
    prices_csv = DATA_DIR / "sample_yfinance_prices.csv"
    prices_df.to_csv(prices_csv, index=False, encoding="utf-8-sig")

    print(f"Saved {news_csv.name}: {len(news_df)} articles across {tickers}")
    print(f"Saved {prices_csv.name}: {len(prices_df)} daily price rows across {tickers}")
    return len(news_df), len(prices_df)


if __name__ == "__main__":
    fetch_financial_phrasebank()
    fetch_yfinance_samples()
