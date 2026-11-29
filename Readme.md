# 📊 Stock Sentiment Analyzer

วิเคราะห์ sentiment ข่าวหุ้นด้วย FinBERT + Streamlit

## โครงสร้างไฟล์
```
stock_sentiment/
├── App.py               ← Streamlit dashboard (รันตัวนี้)
├── sentiment_engine.py  ← FinBERT NLP core
├── news_fetcher.py      ← ดึงข่าวจาก Yahoo Finance / NewsAPI
└── requirements.txt
```

## ติดตั้งและรัน

```bash
# 1. สร้าง virtual environment
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 2. ติดตั้ง dependencies
pip install -r requirements.txt

# 3. รัน dashboard
streamlit run App.py
```

เปิด browser ที่ http://localhost:8501

> ครั้งแรกจะ download FinBERT model ~420MB อัตโนมัติ รอสักครู่

## วิธีใช้

1. ใส่ **ticker** เช่น `AAPL`, `NVDA`, `TSLA`
2. เลือก **news source**: Yahoo Finance (ฟรี) หรือ NewsAPI
3. กด **Analyze** รอผล ~10-30 วินาที

## Sentiment Score

| Score | ความหมาย |
|-------|----------|
| > +0.1 | Positive (bullish) 🟢 |
| -0.1 ถึง +0.1 | Neutral ⚪ |
| < -0.1 | Negative (bearish) 🔴 |

## ขยาย MVP ต่อ

- เพิ่ม Reddit (r/wallstreetbets) ด้วย `praw`
- เพิ่ม alert ส่ง LINE/Telegram เมื่อ sentiment เปลี่ยน
- เก็บ history ใน PostgreSQL แล้ว backtest ว่า sentiment นำราคาได้ไหม
- ใช้ Apache Airflow schedule รันทุก 1 ชั่วโมง

## NewsAPI (optional)

สมัครฟรีที่ https://newsapi.org/  
ใส่ key ใน environment variable:
```bash
export NEWS_API_KEY="your_key_here"
```