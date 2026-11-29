"""
App.py
Streamlit dashboard — Stock Sentiment Analyzer
รัน: streamlit run App.py
"""
import datetime
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from news_fetcher import fetch_news_newsapi, fetch_news_yfinance, time_decay_weights
from sentiment_engine import aggregate_scores, analyze_sentiment, load_finbert

POPULAR_TICKERS = ["AAPL", "NVDA", "TSLA", "MSFT", "AMZN", "GOOGL", "META"]
SENTIMENT_COLORS = {"positive": "#3fb950", "negative": "#f85149", "neutral": "#8b949e"}
BADGE_COLORS = {"positive": "green", "negative": "red", "neutral": "gray"}
BADGE_ICONS = {
    "positive": ":material/trending_up:",
    "negative": ":material/trending_down:",
    "neutral": ":material/trending_flat:",
}


@st.cache_resource(show_spinner=False)
def get_finbert_pipeline():
    return load_finbert()


@st.cache_data(ttl="5m", show_spinner=False)
def fetch_price_data(ticker: str, period: str) -> tuple[pd.DataFrame, float | None, float, str]:
    """ดึงราคาหุ้นย้อนหลังและราคาปัจจุบันจาก Yahoo Finance พร้อม cache 5 นาที"""
    current_price = None
    price_change_pct = 0.0
    company_short_name = ticker
    try:
        tk = yf.Ticker(ticker)
        hist = tk.history(period=period)
        info = tk.info or {}
        company_short_name = info.get("shortName") or info.get("longName") or ticker
        current_price = info.get("currentPrice") or info.get("regularMarketPrice")
        if current_price is None and not hist.empty:
            current_price = float(hist["Close"].iloc[-1])

        raw_change = info.get("regularMarketChangePercent")
        if raw_change is not None:
            price_change_pct = float(raw_change)
        elif len(hist) >= 2 and hist["Close"].iloc[-2] != 0:
            prev_close = float(hist["Close"].iloc[-2])
            last_close = float(hist["Close"].iloc[-1])
            price_change_pct = ((last_close - prev_close) / prev_close) * 100.0
        return hist, current_price, price_change_pct, company_short_name
    except Exception:
        return pd.DataFrame(), None, 0.0, ticker


def init_session_state() -> None:
    defaults = {
        "ticker_input": "AAPL",
        "quick_ticker": "AAPL",
        "analysis": None,
        "auto_run": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def on_quick_ticker_change() -> None:
    picked = st.session_state.get("quick_ticker")
    if picked:
        st.session_state["ticker_input"] = picked
        st.session_state["auto_run"] = True


def trigger_sample_ticker(symbol: str) -> None:
    st.session_state["ticker_input"] = symbol
    st.session_state["quick_ticker"] = symbol
    st.session_state["auto_run"] = True


def run_analysis(
    ticker: str,
    company_name: str,
    news_source: str,
    api_key: str | None,
    days_back: int,
    max_articles: int,
    use_time_decay: bool,
    price_period: str,
) -> dict | None:
    """รันขั้นตอนดึงข่าว วิเคราะห์ FinBERT และดึงราคาหุ้น"""
    with st.status(f"Analyzing {ticker}...", expanded=True) as status:
        st.write(":material/newspaper: Fetching latest news...")
        try:
            if news_source == "NewsAPI":
                articles = fetch_news_newsapi(ticker, company_name, days_back, max_articles, api_key)
            else:
                articles = fetch_news_yfinance(ticker, max_articles)
        except Exception as exc:
            status.update(label="Failed to fetch news", state="error", expanded=True)
            st.error(f"ดึงข่าวไม่สำเร็จ: {exc}", icon=":material/error:")
            return None

        if not articles:
            status.update(label=f"No news found for {ticker}", state="error", expanded=True)
            st.warning(
                f"ไม่พบข่าวสำหรับ {ticker} ลองเปลี่ยน ticker หรือสลับแหล่งข่าว",
                icon=":material/warning:",
            )
            return None

        st.write(f":material/psychology: Running FinBERT sentiment analysis on {len(articles)} articles...")
        try:
            get_finbert_pipeline()
            sentiments = analyze_sentiment([a.full_text for a in articles])
        except Exception as exc:
            status.update(label="FinBERT model error", state="error", expanded=True)
            st.error(
                f"โหลดหรือรันโมเดล FinBERT ไม่สำเร็จ (ครั้งแรกต้องใช้อินเทอร์เน็ตดาวน์โหลด ~420MB): {exc}",
                icon=":material/error:",
            )
            return None

        weights = time_decay_weights(articles) if use_time_decay else None
        agg = aggregate_scores(sentiments, weights)

        st.write(":material/candlestick_chart: Loading stock price history...")
        hist, current_price, price_change_pct, display_name = fetch_price_data(ticker, price_period)

        status.update(
            label=f"Analysis ready — {ticker} ({len(articles)} articles)",
            state="complete",
            expanded=False,
        )

    return {
        "ticker": ticker,
        "display_name": display_name,
        "source_label": news_source,
        "price_period": price_period,
        "articles": articles,
        "sentiments": sentiments,
        "agg": agg,
        "hist": hist,
        "current_price": current_price,
        "price_change_pct": price_change_pct,
        "fetched_at": datetime.datetime.now().strftime("%H:%M:%S"),
    }


def render_kpi_row(res: dict) -> None:
    agg = res["agg"]
    sentiments = res["sentiments"]
    total = len(sentiments)
    pos_count = sum(1 for s in sentiments if s["label"] == "positive")
    neg_count = sum(1 for s in sentiments if s["label"] == "negative")
    neu_count = sum(1 for s in sentiments if s["label"] == "neutral")
    neu_ratio = neu_count / total if total else 0.0

    label = agg["overall_label"]
    compound = agg["compound_avg"]
    current_price = res["current_price"]
    price_change_pct = res["price_change_pct"]
    hist = res["hist"]

    price_display = f"${current_price:,.2f}" if isinstance(current_price, (int, float)) else "N/A"
    sparkline = hist["Close"].tail(14).tolist() if not hist.empty else None
    overall_color = "green" if label == "positive" else "red" if label == "negative" else "off"

    cols = st.columns(5)
    with cols[0]:
        st.metric(
            "Overall sentiment",
            label.upper(),
            delta=f"{compound:+.3f}",
            delta_color=overall_color,
            delta_description="compound",
            border=True,
            height="stretch",
        )
    with cols[1]:
        st.metric(
            "Bullish news",
            f"{agg['bull_ratio'] * 100:.0f}%",
            delta=f"{pos_count}/{total} articles",
            delta_color="green",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
    with cols[2]:
        st.metric(
            "Bearish news",
            f"{agg['bear_ratio'] * 100:.0f}%",
            delta=f"{neg_count}/{total} articles",
            delta_color="red",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
    with cols[3]:
        st.metric(
            "Neutral news",
            f"{neu_ratio * 100:.0f}%",
            delta=f"{neu_count}/{total} articles",
            delta_color="off",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
    with cols[4]:
        st.metric(
            f"Price ({res['ticker']})",
            price_display,
            delta=f"{price_change_pct:+.2f}%",
            delta_color="normal",
            chart_data=sparkline,
            chart_type="line",
            border=True,
            height="stretch",
        )


def render_overview_tab(res: dict, df: pd.DataFrame) -> None:
    sentiments = res["sentiments"]
    ticker = res["ticker"]
    hist = res["hist"]

    chart_col1, chart_col2 = st.columns([2, 1])

    with chart_col1:
        with st.container(border=True):
            st.subheader("Sentiment timeline", icon=":material/bar_chart:")
            df_sorted = df.sort_values("published_at")
            fig_bar = px.bar(
                df_sorted,
                x="published_at",
                y="compound",
                color="label",
                color_discrete_map=SENTIMENT_COLORS,
                labels={"compound": "Compound score", "published_at": "Published", "label": "Sentiment"},
                hover_data={"short_title": True, "source": True, "published_at": False},
            )
            fig_bar.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, title=None),
                margin=dict(l=0, r=0, t=24, b=0),
                height=340,
            )
            fig_bar.add_hline(y=0.1, line_dash="dot", line_color="#3fb950", opacity=0.45)
            fig_bar.add_hline(y=-0.1, line_dash="dot", line_color="#f85149", opacity=0.45)
            st.plotly_chart(
                fig_bar,
                width="stretch",
                alt=f"Sentiment timeline bar chart for {ticker}",
            )

    with chart_col2:
        with st.container(border=True):
            st.subheader("Sentiment breakdown", icon=":material/donut_large:")
            pos_count = sum(1 for s in sentiments if s["label"] == "positive")
            neg_count = sum(1 for s in sentiments if s["label"] == "negative")
            neu_count = sum(1 for s in sentiments if s["label"] == "neutral")

            fig_pie = go.Figure(
                data=[
                    go.Pie(
                        labels=["Positive", "Negative", "Neutral"],
                        values=[pos_count, neg_count, neu_count],
                        hole=0.62,
                        marker_colors=["#3fb950", "#f85149", "#8b949e"],
                        textinfo="percent",
                    )
                ]
            )
            fig_pie.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", yanchor="bottom", y=-0.12),
                margin=dict(l=0, r=0, t=24, b=16),
                height=340,
                annotations=[
                    dict(
                        text=f"<b>{len(sentiments)}</b><br>articles",
                        x=0.5,
                        y=0.5,
                        font_size=14,
                        showarrow=False,
                    )
                ],
            )
            st.plotly_chart(
                fig_pie,
                width="stretch",
                alt=f"Sentiment distribution donut chart for {ticker}",
            )

    if not hist.empty:
        with st.container(border=True):
            st.subheader(f"{ticker} price history ({res['price_period']})", icon=":material/candlestick_chart:")
            fig_price = go.Figure(
                data=[
                    go.Candlestick(
                        x=hist.index,
                        open=hist["Open"],
                        high=hist["High"],
                        low=hist["Low"],
                        close=hist["Close"],
                        increasing_line_color="#3fb950",
                        decreasing_line_color="#f85149",
                        name=ticker,
                    )
                ]
            )
            fig_price.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                xaxis_rangeslider_visible=False,
                hovermode="x unified",
                margin=dict(l=0, r=0, t=12, b=0),
                height=340,
            )
            st.plotly_chart(
                fig_price,
                width="stretch",
                alt=f"Candlestick price chart for {ticker}",
            )


def render_news_tab(df: pd.DataFrame) -> None:
    filter_col, search_col, sort_col = st.columns([2, 2, 1], vertical_alignment="bottom")

    with filter_col:
        selected_labels = st.pills(
            "Filter by sentiment",
            ["positive", "negative", "neutral"],
            selection_mode="multi",
            default=["positive", "negative", "neutral"],
            format_func=str.capitalize,
        )
    with search_col:
        query = st.text_input(
            "Search headlines",
            placeholder="พิมพ์คำค้นหาในหัวข้อข่าวหรือแหล่งข่าว...",
        ).strip().lower()
    with sort_col:
        sort_by = st.selectbox(
            "Sort by",
            ["Newest", "Most positive", "Most negative"],
        )

    filtered = df.copy()
    if selected_labels:
        filtered = filtered[filtered["label"].isin(selected_labels)]
    else:
        filtered = filtered.iloc[0:0]

    if query:
        mask = (
            filtered["title"].str.lower().str.contains(query, regex=False)
            | filtered["source"].str.lower().str.contains(query, regex=False)
        )
        filtered = filtered[mask]

    if sort_by == "Newest":
        filtered = filtered.sort_values("published_at", ascending=False)
    elif sort_by == "Most positive":
        filtered = filtered.sort_values("compound", ascending=False)
    else:
        filtered = filtered.sort_values("compound", ascending=True)

    st.caption(f"แสดง {len(filtered)} จากทั้งหมด {len(df)} ข่าว")

    if filtered.empty:
        st.info("ไม่พบข่าวที่ตรงกับตัวกรอง ลองปรับตัวกรองด้านบน", icon=":material/filter_list:")
        return

    for _, row in filtered.iterrows():
        label = row["label"]
        date_str = (
            row["published_at"].strftime("%d %b %Y · %H:%M UTC")
            if hasattr(row["published_at"], "strftime")
            else str(row["published_at"])
        )
        with st.container(border=True):
            meta_col1, meta_col2 = st.columns([3, 1], vertical_alignment="center")
            with meta_col1:
                st.badge(
                    label.capitalize(),
                    icon=BADGE_ICONS[label],
                    color=BADGE_COLORS[label],
                )
            with meta_col2:
                st.caption(f"Compound: **{row['compound']:+.3f}**", text_alignment="right")

            url = row.get("url") or ""
            if url.startswith(("http://", "https://")):
                st.markdown(f"**[{row['title']}]({url})**")
            else:
                st.markdown(f"**{row['title']}**")

            desc = (row.get("description") or "").strip()
            if desc and desc != row["title"]:
                snippet = desc[:200] + "..." if len(desc) > 200 else desc
                st.caption(snippet)

            st.caption(f"{date_str} · {row['source']}")


def render_export_tab(res: dict, df: pd.DataFrame) -> None:
    st.dataframe(
        df[["title", "source", "published_at", "label", "compound", "positive", "negative", "neutral", "url"]],
        hide_index=True,
        width="stretch",
        alt=f"Sentiment analysis results table for {res['ticker']}",
        column_config={
            "title": st.column_config.TextColumn("Headline", width="large"),
            "source": st.column_config.TextColumn("Source"),
            "published_at": st.column_config.DatetimeColumn("Published (UTC)", format="DD MMM YYYY HH:mm"),
            "label": st.column_config.TextColumn("Sentiment"),
            "compound": st.column_config.NumberColumn("Compound", format="%+.3f"),
            "positive": st.column_config.ProgressColumn("Positive", min_value=0.0, max_value=1.0, format="%.2f"),
            "negative": st.column_config.ProgressColumn("Negative", min_value=0.0, max_value=1.0, format="%.2f"),
            "neutral": st.column_config.ProgressColumn("Neutral", min_value=0.0, max_value=1.0, format="%.2f"),
            "url": st.column_config.LinkColumn("Link", display_text="Open ↗"),
        },
    )

    csv_bytes = df[
        ["title", "source", "published_at", "url", "label", "compound", "positive", "negative", "neutral"]
    ].to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download CSV",
        data=csv_bytes,
        file_name=f"{res['ticker']}_sentiment.csv",
        mime="text/csv",
        icon=":material/download:",
        width="content",
    )


def render_welcome_state() -> None:
    with st.container(border=True):
        st.subheader("เริ่มต้นวิเคราะห์ข่าวหุ้นด้วย FinBERT", icon=":material/rocket_launch:")
        st.markdown(
            "เลือกหุ้นยอดนิยมด้านล่าง หรือพิมพ์ **Ticker symbol** ในแถบด้านซ้ายแล้วกด **Analyze stock** "
            "เพื่อดูคะแนน Sentiment, กราฟแนวโน้ม, ราคาหุ้น และข่าวล่าสุดพร้อมดาวน์โหลด CSV"
        )
        st.caption("คลิกเลือกหุ้นตัวอย่างเพื่อวิเคราะห์ทันที:")
        with st.container(horizontal=True):
            for symbol in ["AAPL", "NVDA", "TSLA", "MSFT", "AMZN"]:
                st.button(
                    f"Analyze {symbol}",
                    key=f"welcome_{symbol}",
                    icon=":material/bolt:",
                    on_click=trigger_sample_ticker,
                    args=(symbol,),
                )


# ──────────────────────────────────────────
# Page setup
# ──────────────────────────────────────────
st.set_page_config(
    page_title="Stock Sentiment Analyzer",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded",
)
init_session_state()

# ──────────────────────────────────────────
# Sidebar — settings
# ──────────────────────────────────────────
with st.sidebar:
    st.header("Settings", icon=":material/tune:")

    st.pills(
        "Popular tickers",
        POPULAR_TICKERS,
        key="quick_ticker",
        on_change=on_quick_ticker_change,
    )

    ticker = st.text_input(
        "Ticker symbol",
        key="ticker_input",
        placeholder="e.g. AAPL, NVDA, TSLA",
    ).strip().upper()

    company_name = st.text_input(
        "Company name (optional)",
        placeholder="e.g. Apple, Nvidia (for NewsAPI)",
    ).strip()

    news_source = st.segmented_control(
        "News source",
        ["Yahoo Finance", "NewsAPI"],
        default="Yahoo Finance",
        required=True,
        width="stretch",
    )

    if news_source == "NewsAPI":
        api_key = st.text_input(
            "NewsAPI key",
            value=os.getenv("NEWS_API_KEY", ""),
            type="password",
            help="สมัครฟรีได้ที่ newsapi.org หรือตั้งค่าใน NEWS_API_KEY",
        )
        days_back = st.slider("Days to look back", 1, 14, 7)
    else:
        api_key = None
        days_back = 7
        st.caption("Yahoo Finance ใช้งานได้ฟรี ไม่ต้องใช้ API key (ดึงข่าวล่าสุด ~10 ข่าว)")

    max_articles = st.slider("Max articles", 5, 50, 20)
    price_period = st.segmented_control(
        "Price history",
        ["1mo", "3mo", "6mo", "1y"],
        default="1mo",
        required=True,
        width="stretch",
    )
    use_time_decay = st.toggle(
        "Time-decay weights",
        value=True,
        help="ให้น้ำหนักข่าวใหม่มากกว่าข่าวเก่า (half-life = 3 วัน)",
    )

    run_btn = st.button(
        "Analyze stock",
        type="primary",
        icon=":material/search:",
        width="stretch",
    )

# ──────────────────────────────────────────
# Header & execution
# ──────────────────────────────────────────
st.title("Stock sentiment analyzer", icon=":material/monitoring:")
st.caption("Powered by ProsusAI/FinBERT · วิเคราะห์อารมณ์ข่าวการเงินและติดตามราคาหุ้น")

should_run = run_btn or st.session_state.pop("auto_run", False)
if should_run:
    if not ticker:
        st.warning("กรุณาระบุ Ticker symbol ก่อนกด Analyze", icon=":material/warning:")
    else:
        result = run_analysis(
            ticker=ticker,
            company_name=company_name,
            news_source=news_source,
            api_key=api_key,
            days_back=days_back,
            max_articles=max_articles,
            use_time_decay=use_time_decay,
            price_period=price_period,
        )
        if result is not None:
            st.session_state["analysis"] = result

# ──────────────────────────────────────────
# Display results or welcome screen
# ──────────────────────────────────────────
analysis = st.session_state.get("analysis")
if analysis is None:
    render_welcome_state()
else:
    st.subheader(
        f"{analysis['ticker']} · {analysis['display_name']}",
        icon=":material/candlestick_chart:",
    )
    st.caption(
        f"แหล่งข่าว: {analysis['source_label']} · {len(analysis['articles'])} บทความ · "
        f"อัปเดตเมื่อ {analysis['fetched_at']}"
    )

    render_kpi_row(analysis)

    articles_df = pd.DataFrame(
        [
            {
                "title": a.title,
                "short_title": a.title[:60] + "..." if len(a.title) > 60 else a.title,
                "description": a.description,
                "source": a.source,
                "published_at": a.published_at,
                "url": a.url,
                "label": s["label"],
                "compound": s["compound"],
                "positive": s["positive"],
                "negative": s["negative"],
                "neutral": s["neutral"],
            }
            for a, s in zip(analysis["articles"], analysis["sentiments"])
        ]
    )

    tab_overview, tab_news, tab_data = st.tabs(
        [
            ":material/monitoring: Overview",
            f":material/newspaper: News ({len(articles_df)})",
            ":material/table_view: Data & export",
        ]
    )

    with tab_overview:
        render_overview_tab(analysis, articles_df)

    with tab_news:
        render_news_tab(articles_df)

    with tab_data:
        render_export_tab(analysis, articles_df)
