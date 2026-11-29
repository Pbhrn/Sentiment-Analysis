"""
sentiment_engine.py
Core NLP engine — ใช้ FinBERT วิเคราะห์ sentiment ข่าวหุ้น
"""
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch
from functools import lru_cache
import re

# ──────────────────────────────────────────
# Load FinBERT model (cache ไว้ไม่ต้อง reload)
# ──────────────────────────────────────────
@lru_cache(maxsize=1)
def load_finbert():
    """โหลด FinBERT จาก HuggingFace (ครั้งแรกจะ download ~420MB)"""
    model_name = "ProsusAI/finbert"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    device = 0 if torch.cuda.is_available() else -1  # ใช้ GPU ถ้ามี
    return pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        device=device,
        top_k=None,  # คืนค่า positive/negative/neutral ทั้งหมด
    )


def clean_text(text: str) -> str:
    """ทำความสะอาดข้อความก่อนส่งเข้า model"""
    text = re.sub(r"http\S+", "", text)           # ลบ URL
    text = re.sub(r"@\w+", "", text)              # ลบ mention
    text = re.sub(r"#\w+", "", text)              # ลบ hashtag
    text = re.sub(r"\s+", " ", text).strip()      # ลบช่องว่างซ้ำ
    return text


def analyze_sentiment(texts: list[str]) -> list[dict]:
    """
    วิเคราะห์ sentiment หลายข้อความพร้อมกัน
    
    Returns:
        list of {
            "label": "positive" | "negative" | "neutral",
            "score": float (0-1),
            "positive": float,
            "negative": float,
            "neutral": float,
            "compound": float  (-1 ถึง +1 คล้าย VADER)
        }
    """
    if not texts:
        return []

    nlp = load_finbert()
    cleaned = [clean_text(t) for t in texts]

    raw_results = nlp(cleaned, batch_size=16, truncation=True, max_length=512)
    results = []
    for raw in raw_results:
        scores = {item["label"].lower(): item["score"] for item in raw}
        
        # คำนวณ compound score (-1 = negative มาก, +1 = positive มาก)
        compound = scores.get("positive", 0) - scores.get("negative", 0)
        
        # label ที่มี score สูงสุด
        label = max(scores, key=scores.get)
        
        results.append({
            "label": label,
            "score": scores[label],
            "positive": round(scores.get("positive", 0), 4),
            "negative": round(scores.get("negative", 0), 4),
            "neutral":  round(scores.get("neutral", 0), 4),
            "compound": round(compound, 4),
        })
    
    return results


def aggregate_scores(sentiment_list: list[dict], weights: list[float] = None) -> dict:
    """
    รวม sentiment หลายข่าวเป็น score เดียวของหุ้น
    
    Args:
        sentiment_list: ผลจาก analyze_sentiment()
        weights: น้ำหนักแต่ละข่าว (เช่น ข่าวใหม่กว่า = น้ำหนักมากกว่า)
    
    Returns:
        {
            "overall_label": str,
            "compound_avg": float,
            "bull_ratio": float,   # % ข่าว positive
            "bear_ratio": float,   # % ข่าว negative  
            "news_count": int,
        }
    """
    if not sentiment_list:
        return {"overall_label": "neutral", "compound_avg": 0.0,
                "bull_ratio": 0.0, "bear_ratio": 0.0, "news_count": 0}

    n = len(sentiment_list)
    if weights is None:
        weights = [1.0] * n
    elif len(weights) != n:
        raise ValueError(f"weights length ({len(weights)}) must match sentiment_list length ({n})")

    total_w = sum(weights)
    if total_w <= 0:
        weights = [1.0] * n
        total_w = float(n)
    compound_avg = sum(s["compound"] * w for s, w in zip(sentiment_list, weights)) / total_w

    bull_ratio = sum(1 for s in sentiment_list if s["label"] == "positive") / n
    bear_ratio = sum(1 for s in sentiment_list if s["label"] == "negative") / n

    if compound_avg > 0.1:
        overall_label = "positive"
    elif compound_avg < -0.1:
        overall_label = "negative"
    else:
        overall_label = "neutral"

    return {
        "overall_label": overall_label,
        "compound_avg": round(compound_avg, 4),
        "bull_ratio": round(bull_ratio, 4),
        "bear_ratio": round(bear_ratio, 4),
        "news_count": n,
    }