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
        title = (a.get("title") or "").strip()
        if not title or title == "[Removed]":
            continue
        desc = (a.get("description") or "").strip()
        full_text = f"{title}. {desc}".strip() if desc else title
        articles.append(NewsArticle(
            title=title,
            description=desc,
            source=(a.get("source") or {}).get("name", "unknown"),
            url=a.get("url", ""),
            published_at=_parse_date(a.get("publishedAt", "")),
            full_text=full_text,
        ))

    return articles


# ──────────────────────────────────────────
# yfinance — ข่าวฟรี ไม่ต้อง API key
# ──────────────────────────────────────────
def fetch_news_yfinance(ticker: str, max_articles: int = 20) -> list[NewsArticle]:
    """ดึงข่าวจาก Yahoo Finance (ฟรี ไม่ต้อง key)"""
    tk = yf.Ticker(ticker)
    articles = []
    seen = set()

    for item in (tk.news or []):
        if len(articles) >= max_articles:
            break
        content = item.get("content") or {}
        title   = (content.get("title") or item.get("title") or "").strip()
        summary = (content.get("summary") or item.get("summary") or "").strip()
        if not title and not summary:
            continue
        pub_raw = content.get("pubDate") or item.get("providerPublishTime") or 0
        source  = (content.get("provider") or {}).get("displayName") or item.get("publisher") or "Yahoo Finance"
        url     = (content.get("canonicalUrl") or {}).get("url") or item.get("link") or ""

        dedup_key = (title, url)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        full_text = f"{title}. {summary}".strip() if summary else title
        articles.append(NewsArticle(
            title=title,
            description=summary,
            source=source,
            url=url,
            published_at=_parse_date(pub_raw),
            full_text=full_text,
        ))

    return articles


# ──────────────────────────────────────────
# Helper
# ──────────────────────────────────────────
def _parse_date(raw) -> datetime.datetime:
    if isinstance(raw, (int, float)) and raw > 0:
        return datetime.datetime.fromtimestamp(raw, tz=datetime.timezone.utc)
    if isinstance(raw, str) and raw.strip():
        try:
            dt = datetime.datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
            if dt.tzinfo is None:
                return dt.replace(tzinfo=datetime.timezone.utc)
            return dt.astimezone(datetime.timezone.utc)
        except Exception:
            pass
    return datetime.datetime.now(tz=datetime.timezone.utc)


def time_decay_weights(articles: list[NewsArticle], half_life_days: float = 3.0) -> list[float]:
    """
    คำนวณ weight ตามความใหม่ของข่าว
    ข่าวใหม่ = weight มาก, ข่าวเก่า = weight น้อย (exponential decay)
    """
    import math
    if half_life_days <= 0:
        return [1.0] * len(articles)
    now = datetime.datetime.now(tz=datetime.timezone.utc)
    weights = []
    for a in articles:
        pub = a.published_at
        if pub.tzinfo is None:
            pub = pub.replace(tzinfo=datetime.timezone.utc)
        days_old = max(0.0, (now - pub).total_seconds() / 86400)
        w = math.exp(-days_old / half_life_days)
        weights.append(max(w, 0.01))  # floor ที่ 1% ไม่ให้เป็น 0
    return weights