"""
app.py
Streamlit dashboard — Stock Sentiment Analyzer
รัน: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import yfinance as yf
import datetime
import time

from news_fetcher import fetch_news_yfinance, fetch_news_newsapi, time_decay_weights
from sentiment_engine import analyze_sentiment, aggregate_scores, load_finbert

@st.cache_resource(show_spinner="⏳ Loading FinBERT (ครั้งแรกอาจใช้เวลาสักครู่)...")
def warmup_model():
    return load_finbert()

# ──────────────────────────────────────────
# Page config
# ──────────────────────────────────────────
st.set_page_config(
    page_title="Stock Sentiment Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────
# CSS — dark finance aesthetic
# ──────────────────────────────────────────
st.markdown("""
<style>
  [data-testid="stAppViewContainer"] { background: #0d1117; }
  [data-testid="stSidebar"]          { background: #161b22; border-right: 1px solid #30363d; }
  h1, h2, h3                         { color: #e6edf3; }
  .metric-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
  }
  .metric-card .value { font-size: 2rem; font-weight: 700; }
  .positive { color: #3fb950; }
  .negative { color: #f85149; }
  .neutral  { color: #8b949e; }
  .news-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 14px;
    margin-bottom: 10px;
  }
  .badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 12px;
    font-size: 0.75rem;
    font-weight: 600;
  }
  .badge-pos { background: #1a3d2b; color: #3fb950; }
  .badge-neg { background: #3d1a1a; color: #f85149; }
  .badge-neu { background: #2d2d2d; color: #8b949e; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────
# Sidebar — inputs
# ──────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    ticker = st.text_input("Ticker symbol", value="AAPL", placeholder="AAPL, NVDA, TSLA...").upper()
    company_name = st.text_input("Company name (optional)", placeholder="Apple, Nvidia...")

    news_source = st.selectbox("News source", ["Yahoo Finance (free)", "NewsAPI (key required)"])
    if news_source == "NewsAPI (key required)":
        api_key = st.text_input("NewsAPI Key", type="password")
        days_back = st.slider("Days to look back", 1, 14, 7)
    else:
        api_key = None
        days_back = 7

    max_articles = st.slider("Max articles", 5, 50, 20)
    use_time_decay = st.toggle("Time-decay weights (ข่าวใหม่ = น้ำหนักมากกว่า)", value=True)

    st.markdown("---")
    run_btn = st.button("🔍 Analyze", type="primary", use_container_width=True)


# ──────────────────────────────────────────
# Header
# ──────────────────────────────────────────
warmup_model()  # โหลด model ตอน app เริ่ม — ไม่ต้องรอตอนกด Analyze

st.markdown(f"# 📊 Stock Sentiment Analyzer")
st.markdown(f"Powered by **FinBERT** · NLP สำหรับข้อความการเงิน")
st.markdown("---")


# ──────────────────────────────────────────
# Main analysis
# ──────────────────────────────────────────
if run_btn:
    # 1. ดึงข่าว
    with st.spinner(f"กำลังดึงข่าว {ticker}..."):
        try:
            if news_source == "NewsAPI (key required)":
                articles = fetch_news_newsapi(ticker, company_name, days_back, max_articles, api_key)
            else:
                articles = fetch_news_yfinance(ticker, max_articles)

            if not articles:
                st.warning(f"ไม่พบข่าวสำหรับ {ticker} ลองเปลี่ยน ticker หรือแหล่งข่าว")
                st.stop()

            st.success(f"พบ {len(articles)} บทความ")
        except Exception as e:
            st.error(f"ดึงข่าวไม่ได้: {e}")
            st.stop()

    # 2. วิเคราะห์ sentiment
    with st.spinner("กำลังวิเคราะห์ sentiment ด้วย FinBERT... (ครั้งแรกอาจใช้เวลาสักครู่)"):
        texts = [a.full_text for a in articles]
        sentiments = analyze_sentiment(texts)

    # 3. คำนวณ weights
    weights = time_decay_weights(articles) if use_time_decay else None
    agg = aggregate_scores(sentiments, weights)

    # 4. ดึงราคาหุ้น
    with st.spinner("ดึงราคาหุ้น..."):
        try:
            tk = yf.Ticker(ticker)
            hist = tk.history(period="1mo")
            info = tk.info
            current_price = info.get("currentPrice") or info.get("regularMarketPrice", "N/A")
            price_change_pct = info.get("regularMarketChangePercent", 0)
        except Exception:
            hist = pd.DataFrame()
            current_price = "N/A"
            price_change_pct = 0

    # ──────────────────────────────────────
    # Display — Metrics row
    # ──────────────────────────────────────
    label = agg["overall_label"]
    label_class = {"positive": "positive", "negative": "negative", "neutral": "neutral"}[label]
    label_emoji = {"positive": "🟢", "negative": "🔴", "neutral": "⚪"}[label]

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.markdown(f"""<div class="metric-card">
            <div style="color:#8b949e;font-size:.85rem">Overall Sentiment</div>
            <div class="value {label_class}">{label_emoji} {label.upper()}</div>
        </div>""", unsafe_allow_html=True)

    with col2:
        compound = agg["compound_avg"]
        c_color = "positive" if compound > 0 else "negative" if compound < 0 else "neutral"
        st.markdown(f"""<div class="metric-card">
            <div style="color:#8b949e;font-size:.85rem">Compound Score</div>
            <div class="value {c_color}">{compound:+.3f}</div>
        </div>""", unsafe_allow_html=True)

    with col3:
        st.markdown(f"""<div class="metric-card">
            <div style="color:#8b949e;font-size:.85rem">Bull Ratio 🐂</div>
            <div class="value positive">{agg['bull_ratio']*100:.0f}%</div>
        </div>""", unsafe_allow_html=True)

    with col4:
        st.markdown(f"""<div class="metric-card">
            <div style="color:#8b949e;font-size:.85rem">Bear Ratio 🐻</div>
            <div class="value negative">{agg['bear_ratio']*100:.0f}%</div>
        </div>""", unsafe_allow_html=True)

    with col5:
        pc_color = "positive" if price_change_pct >= 0 else "negative"
        sign = "+" if price_change_pct >= 0 else ""
        st.markdown(f"""<div class="metric-card">
            <div style="color:#8b949e;font-size:.85rem">Price ({ticker})</div>
            <div class="value">${current_price}</div>
            <div class="{pc_color}" style="font-size:.9rem">{sign}{price_change_pct:.2f}%</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ──────────────────────────────────────
    # Charts row
    # ──────────────────────────────────────
    chart_col1, chart_col2 = st.columns([2, 1])

    with chart_col1:
        # Sentiment over time (bar chart)
        df = pd.DataFrame({
            "title": [a.title[:60] + "..." if len(a.title) > 60 else a.title for a in articles],
            "published_at": [a.published_at for a in articles],
            "compound": [s["compound"] for s in sentiments],
            "label": [s["label"] for s in sentiments],
            "source": [a.source for a in articles],
        })
        df = df.sort_values("published_at")

        color_map = {"positive": "#3fb950", "negative": "#f85149", "neutral": "#8b949e"}
        fig_bar = px.bar(
            df, x="published_at", y="compound",
            color="label", color_discrete_map=color_map,
            title=f"Sentiment timeline — {ticker}",
            labels={"compound": "Compound Score", "published_at": "Published"},
            hover_data=["title", "source"],
        )
        fig_bar.update_layout(
            plot_bgcolor="#0d1117", paper_bgcolor="#161b22",
            font_color="#e6edf3", title_font_size=14,
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(l=0, r=0, t=40, b=0),
        )
        fig_bar.add_hline(y=0.1, line_dash="dot", line_color="#3fb950", opacity=0.4)
        fig_bar.add_hline(y=-0.1, line_dash="dot", line_color="#f85149", opacity=0.4)
        st.plotly_chart(fig_bar, use_container_width=True)

    with chart_col2:
        # Sentiment breakdown — donut chart
        pos_count = sum(1 for s in sentiments if s["label"] == "positive")
        neg_count = sum(1 for s in sentiments if s["label"] == "negative")
        neu_count = sum(1 for s in sentiments if s["label"] == "neutral")

        fig_pie = go.Figure(data=[go.Pie(
            labels=["Positive", "Negative", "Neutral"],
            values=[pos_count, neg_count, neu_count],
            hole=0.6,
            marker_colors=["#3fb950", "#f85149", "#4d5560"],
            textfont_color="#e6edf3",
        )])
        fig_pie.update_layout(
            title=f"Sentiment breakdown",
            plot_bgcolor="#0d1117", paper_bgcolor="#161b22",
            font_color="#e6edf3", title_font_size=14,
            legend=dict(orientation="h"),
            margin=dict(l=0, r=0, t=40, b=0),
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    # Price chart (if available)
    if not hist.empty:
        fig_price = go.Figure()
        fig_price.add_trace(go.Candlestick(
            x=hist.index,
            open=hist["Open"], high=hist["High"],
            low=hist["Low"],  close=hist["Close"],
            increasing_line_color="#3fb950",
            decreasing_line_color="#f85149",
            name=ticker,
        ))
        fig_price.update_layout(
            title=f"{ticker} — Price (1 month)",
            plot_bgcolor="#0d1117", paper_bgcolor="#161b22",
            font_color="#e6edf3",
            xaxis_rangeslider_visible=False,
            margin=dict(l=0, r=0, t=40, b=0),
        )
        st.plotly_chart(fig_price, use_container_width=True)

    # ──────────────────────────────────────
    # News cards
    # ──────────────────────────────────────
    st.markdown("### 📰 News articles")

    df_display = df.sort_values("compound", ascending=False)
    for _, row in df_display.iterrows():
        badge_class = f"badge-{'pos' if row['label']=='positive' else 'neg' if row['label']=='negative' else 'neu'}"
        date_str = row["published_at"].strftime("%d %b %Y") if hasattr(row["published_at"], "strftime") else str(row["published_at"])
        st.markdown(f"""
        <div class="news-card">
          <span class="badge {badge_class}">{row['label'].upper()}</span>
          <span style="color:#8b949e;font-size:.8rem;margin-left:8px">{date_str} · {row['source']}</span>
          <div style="color:#e6edf3;margin-top:6px;font-size:.95rem">{row['title']}</div>
          <div style="color:#3fb950;font-size:.8rem;margin-top:4px">Compound: {row['compound']:+.3f}</div>
        </div>
        """, unsafe_allow_html=True)

    # ──────────────────────────────────────
    # Raw data export
    # ──────────────────────────────────────
    with st.expander("📥 Export data"):
        export_df = pd.DataFrame([
            {
                "title": a.title,
                "source": a.source,
                "published_at": a.published_at,
                "url": a.url,
                "label": s["label"],
                "compound": s["compound"],
                "positive": s["positive"],
                "negative": s["negative"],
                "neutral": s["neutral"],
            }
            for a, s in zip(articles, sentiments)
        ])
        st.dataframe(export_df, use_container_width=True)
        csv = export_df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download CSV", csv, f"{ticker}_sentiment.csv", "text/csv")

else:
    # Placeholder
    st.markdown("""
    <div style="text-align:center;padding:80px 0;color:#8b949e">
        <div style="font-size:3rem">📈</div>
        <div style="font-size:1.2rem;margin-top:16px">ใส่ ticker แล้วกด <b>Analyze</b> เพื่อเริ่มต้น</div>
        <div style="font-size:.9rem;margin-top:8px">รองรับหุ้น US เช่น AAPL, NVDA, TSLA, MSFT, AMZN</div>
    </div>
    """, unsafe_allow_html=True)