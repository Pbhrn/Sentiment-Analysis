"""
news_fetcher.py
ดึงข่าวจาก NewsAPI และ yfinance
"""
import os
import datetime
from newsapi import NewsApiClient
import yfinance as yf
from dataclasses import dataclass

# ──────────────────────────────────────────
# Data model
# ──────────────────────────────────────────
@dataclass
class NewsArticle:
    title: str
    description: str
    source: str
    url: str
    published_at: datetime.datetime
    full_text: str = ""  # title + description รวมกัน


# ──────────────────────────────────────────
# NewsAPI
# ──────────────────────────────────────────
def fetch_news_newsapi(
    ticker: str,
    company_name: str = "",
    days_back: int = 7,
    max_articles: int = 30,
    api_key: str = None,
) -> list[NewsArticle]:
    """
    ดึงข่าวจาก NewsAPI
    
    Args:
        ticker: ชื่อหุ้น เช่น "AAPL", "NVDA"
        company_name: ชื่อบริษัท เช่น "Apple", "Nvidia" (ค้นหาได้แม่นขึ้น)
        days_back: ดึงย้อนหลังกี่วัน (free plan จำกัด 30 วัน)
        max_articles: จำนวนข่าวสูงสุด
        api_key: NewsAPI key (หรือใส่ใน env NEWS_API_KEY)
    """
    key = api_key or os.getenv("NEWS_API_KEY")
    if not key:
        raise ValueError("ต้องการ NEWS_API_KEY — สมัครฟรีที่ https://newsapi.org/")

    newsapi = NewsApiClient(api_key=key)
    query = f"{ticker} OR {company_name}" if company_name else ticker
    from_date = (datetime.datetime.now() - datetime.timedelta(days=days_back)).strftime("%Y-%m-%d")

    response = newsapi.get_everything(
        q=query,
        from_param=from_date,
        language="en",
        sort_by="relevancy",
        page_size=min(max_articles, 100),
    )

    articles = []
    for a in response.get("articles", []):
        title = a.get("title") or ""
        desc  = a.get("description") or ""
        articles.append(NewsArticle(
            title=title,
            description=desc,
            source=a.get("source", {}).get("name", "unknown"),
            url=a.get("url", ""),
            published_at=_parse_date(a.get("publishedAt", "")),
            full_text=f"{title}. {desc}".strip(),
        ))

    return articles


# ──────────────────────────────────────────
# yfinance — ข่าวฟรี ไม่ต้อง API key
# ──────────────────────────────────────────
def fetch_news_yfinance(ticker: str, max_articles: int = 20) -> list[NewsArticle]:
    """ดึงข่าวจาก Yahoo Finance (ฟรี ไม่ต้อง key)"""
    tk = yf.Ticker(ticker)
    articles = []

    for item in (tk.news or [])[:max_articles]:
        content = item.get("content", {})
        title   = content.get("title") or item.get("title", "")
        summary = content.get("summary") or ""
        pub_raw = content.get("pubDate") or item.get("providerPublishTime", 0)
        source  = (content.get("provider") or {}).get("displayName", "Yahoo Finance")
        url     = (content.get("canonicalUrl") or {}).get("url", "")

        articles.append(NewsArticle(
            title=title,
            description=summary,
            source=source,
            url=url,
            published_at=_parse_date(pub_raw),
            full_text=f"{title}. {summary}".strip(),
        ))

    return articles


# ──────────────────────────────────────────
# Helper
# ──────────────────────────────────────────
def _parse_date(raw) -> datetime.datetime:
    if isinstance(raw, (int, float)):
        return datetime.datetime.fromtimestamp(raw)
    try:
        return datetime.datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except Exception:
        return datetime.datetime.now()


def time_decay_weights(articles: list[NewsArticle], half_life_days: float = 3.0) -> list[float]:
    """
    คำนวณ weight ตามความใหม่ของข่าว
    ข่าวใหม่ = weight มาก, ข่าวเก่า = weight น้อย (exponential decay)
    """
    import math
    now = datetime.datetime.now(tz=datetime.timezone.utc)
    weights = []
    for a in articles:
        pub = a.published_at
        if pub.tzinfo is None:
            pub = pub.replace(tzinfo=datetime.timezone.utc)
        days_old = (now - pub).total_seconds() / 86400
        w = math.exp(-days_old / half_life_days)
        weights.append(max(w, 0.01))  # floor ที่ 1% ไม่ให้เป็น 0
    return weights