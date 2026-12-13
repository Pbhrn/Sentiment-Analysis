# 📊 Stock Sentiment Analyzer (v0.1)

ระบบวิเคราะห์อารมณ์ข่าวหุ้น (Financial News Sentiment Analysis) ด้วยโมเดล **ProsusAI/FinBERT** และแสดงผลผ่าน **Streamlit Dashboard** ควบคู่กับกราฟราคาหุ้นแบบโต้ตอบได้

---

## โครงสร้างโปรเจกต์

```text
Sentiment/
├── .streamlit/
│   └── config.toml        ← ธีม Light/Dark และ Typography สำหรับ Dashboard
├── tests/
│   └── test_core.py       ← Unit tests (mock yfinance / NewsAPI / FinBERT)
├── App.py                 ← Streamlit Dashboard (entry point)
├── sentiment_engine.py    ← FinBERT NLP core (cleaning, scoring, aggregation)
├── news_fetcher.py        ← ดึงข่าวจาก Yahoo Finance / NewsAPI + time-decay weights
├── requirements.txt       ← Python dependencies
└── Readme.md
```

---

## สถาปัตยกรรมการทำงาน (Pipeline)

```mermaid
flowchart LR
    A["News Source\n(Yahoo Finance / NewsAPI)"] --> B["Preprocessing\n(Deduplicate + clean_text)"]
    B --> C["NLP Engine\n(ProsusAI/finbert)"]
    C --> D["Aggregation\n(compound + time_decay_weights)"]
    D --> E["Streamlit Dashboard\n(KPIs, Charts, News, CSV Export)"]
    F["Price History\n(yfinance)"] --> E
```

---

## ฟีเจอร์ที่พัฒนาแล้วในเวอร์ชันปัจจุบัน (v0.1)

1. **Data Ingestion (`news_fetcher.py`)**
   - รองรับ **Yahoo Finance (`yfinance`)** ฟรี ไม่ต้องใช้ API key พร้อม deduplication และรองรับ schema ข่าวทั้งแบบใหม่และแบบเก่า
   - รองรับ **NewsAPI (`newsapi-python`)** ค้นหาด้วย ticker + ชื่อบริษัท กำหนดจำนวนวันย้อนหลังได้ (`1–14` วัน) และกรองข่าว `[Removed]` อัตโนมัติ
   - คำนวณ **Time-decay weights** แบบ exponential decay (`half_life_days = 3.0`, ค่าต่ำสุด `0.01`) เพื่อให้น้ำหนักข่าวใหม่มากกว่าข่าวเก่า
2. **Sentiment Engine (`sentiment_engine.py`)**
   - ทำความสะอาดข้อความ (`clean_text`) ลบ URL, `@mention`, `#hashtag` และช่องว่างซ้ำ
   - วิเคราะห์ด้วย `ProsusAI/finbert` (batch size `16`, `max_length = 512`, `top_k=None`, รองรับ CUDA อัตโนมัติหากมี GPU)
   - คำนวณ `compound = positive - negative` (ช่วง `-1` ถึง `+1`) และสรุปผลรวม (`overall_label`, `compound_avg`, `bull_ratio`, `bear_ratio`)
3. **Interactive Dashboard (`App.py` + `.streamlit/config.toml`)**
   - **Sidebar Controls**: เลือกหุ้นยอดนิยม (`AAPL`, `NVDA`, `TSLA`, `MSFT`, `AMZN`, `GOOGL`, `META`) หรือพิมพ์ Ticker เอง, สลับแหล่งข่าว, ปรับ `Max articles` (`5–50`), เลือกช่วงราคา (`1mo`, `3mo`, `6mo`, `1y`), และเปิด/ปิด Time-decay weights
   - **KPI Summary Row**: แสดง Overall sentiment, % Bullish, % Bearish, % Neutral และราคาปัจจุบันพร้อม Sparkline
   - **3 แท็บหลัก**:
     - `Overview`: กราฟแท่ง Sentiment timeline, Donut breakdown และ Candlestick price chart
     - `News`: กรองตาม sentiment, ค้นหาหัวข้อ/แหล่งข่าว และเรียงลำดับ (`Newest`, `Most positive`, `Most negative`)
     - `Data & export`: ตารางผลคะแนนรายบทความพร้อมปุ่มดาวน์โหลด CSV

---

## การติดตั้งและรันใช้งาน

> ทดสอบแล้วบน **Python 3.12.10** (ครั้งแรกที่วิเคราะห์ระบบจะดาวน์โหลดโมเดล `ProsusAI/finbert` จาก Hugging Face ~420MB อัตโนมัติ)

```bash
# 1. สร้างและเปิดใช้งาน virtual environment
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Windows (CMD)
.venv\Scripts\activate.bat
# macOS / Linux
source .venv/bin/activate

# 2. ติดตั้ง dependencies
pip install -r requirements.txt

# 3. รัน dashboard
streamlit run App.py
```

เปิดเบราว์เซอร์ที่ `http://localhost:8501`

---

## วิธีใช้งานเบื้องต้น

1. เลือกหุ้นจากปุ่ม **Popular tickers** หรือพิมพ์ **Ticker symbol** เช่น `AAPL`, `NVDA`, `TSLA`
2. เลือกแหล่งข่าว: **Yahoo Finance** (ฟรี ไม่ต้องใช้ key) หรือ **NewsAPI**
3. ปรับจำนวนข่าว ช่วงเวลาราคา และตัวเลือก **Time-decay weights**
4. กด **Analyze stock**

## เกณฑ์คะแนน Sentiment

| Compound Score (`positive - negative`) | ความหมาย |
|---|---|
| `> +0.1` | Positive (Bullish) |
| `-0.1` ถึง `+0.1` | Neutral |
| `< -0.1` | Negative (Bearish) |

---

## การรัน Unit Tests

โปรเจกต์มี unit tests สำหรับ `news_fetcher.py` และ `sentiment_engine.py` (ใช้ mock สำหรับ external API และ FinBERT):

```bash
python -m unittest discover -s tests -v
```

---

## NewsAPI (Optional)

สมัครฟรีได้ที่ https://newsapi.org/ แล้วตั้งค่า environment variable `NEWS_API_KEY` (หรือกรอกในช่อง Sidebar ของแอปโดยตรง):

```powershell
# Windows (PowerShell)
$env:NEWS_API_KEY="your_key_here"
```

```bash
# macOS / Linux
export NEWS_API_KEY="your_key_here"
```

---

## ข้อจำกัดปัจจุบันและแผนพัฒนาต่อ (Phase 2 Roadmap)

- **ข้อจำกัดปัจจุบัน**: ยังดึงข่าวเฉพาะช่วงปัจจุบัน (ยังไม่เก็บประวัติย้อนหลัง), วิเคราะห์เฉพาะข่าวภาษาอังกฤษ และกราฟ Sentiment กับราคายังแสดงแยกกัน
- **แผนพัฒนาต่อ**:
  - เก็บผลวิเคราะห์และราคาปิดลงฐานข้อมูล (SQLite / PostgreSQL) และตั้ง schedule ดึงข้อมูลอัตโนมัติ (เช่น Airflow / cron)
  - นำ Sentiment มาซ้อน/วิเคราะห์สหสัมพันธ์กับราคาหุ้น และทำ Backtest ว่า sentiment นำราคาได้หรือไม่
  - ประเมินความแม่นยำของ FinBERT บนชุดข้อมูลข่าวการเงินที่มีเฉลย (เช่น Accuracy / F1-score)
  - เพิ่มแหล่งข้อมูลโซเชียล เช่น Reddit (`praw`) และระบบแจ้งเตือนผ่าน LINE / Telegram เมื่อ sentiment เปลี่ยนแปลงแรง