"""
scripts/generate_figures.py
สร้างรูปภาพความละเอียดสูง (PNG) สำหรับสไลด์นำเสนอครั้งที่ 1
จากผลลัพธ์จริงใน data/preliminary_results.json และ data/sample_yfinance_prices.csv
"""
from pathlib import Path
import json
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"

FONT_REG = "C:/Windows/Fonts/LeelawUI.ttf"
FONT_BOLD = "C:/Windows/Fonts/LeelaUIb.ttf"

BG = "#F8FAFC"
CARD = "#FFFFFF"
BORDER = "#CBD5E1"
TEXT = "#0F172A"
MUTED = "#475569"
BLUE = "#2563EB"
BLUE_LIGHT = "#DBEAFE"
TEAL = "#0D9488"
TEAL_LIGHT = "#CCFBF1"
AMBER = "#D97706"
AMBER_LIGHT = "#FEF3C7"
RED = "#DC2626"
GREEN = "#16A34A"
SLATE_DARK = "#1E293B"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size=size)


def draw_rounded_box(draw: ImageDraw.ImageDraw, xy: tuple[int, int, int, int], fill: str, outline: str, radius: int = 16, width: int = 2):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def draw_arrow(draw: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, color: str = "#64748B", width: int = 4):
    draw.line((x1, y1, x2, y2), fill=color, width=width)
    # Arrowhead pointing right or along segment
    dx, dy = x2 - x1, y2 - y1
    length = max((dx * dx + dy * dy) ** 0.5, 1.0)
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    tip = (x2, y2)
    left = (x2 - 14 * ux + 7 * px, y2 - 14 * uy + 7 * py)
    right = (x2 - 14 * ux - 7 * px, y2 - 14 * uy - 7 * py)
    draw.polygon([tip, left, right], fill=color)


def draw_centered_lines(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], lines: list[tuple[str, ImageFont.FreeTypeFont, str]], line_gap: int = 8):
    x0, y0, x1, y1 = box
    heights = []
    for txt, fnt, _ in lines:
        bb = draw.textbbox((0, 0), txt, font=fnt)
        heights.append(bb[3] - bb[1])
    total_h = sum(heights) + line_gap * (len(lines) - 1)
    y = y0 + (y1 - y0 - total_h) / 2
    for (txt, fnt, col), h in zip(lines, heights):
        bb = draw.textbbox((0, 0), txt, font=fnt)
        w = bb[2] - bb[0]
        x = x0 + (x1 - x0 - w) / 2
        draw.text((x, y), txt, font=fnt, fill=col)
        y += h + line_gap


def make_pipeline_figure():
    """Fig 1: Research Pipeline (Multimodal LLM + 1D-CNN)"""
    W, H = 1600, 900
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    draw.text((60, 42), "Research Pipeline: Multimodal Stock Trend Forecasting (LLM + 1D-CNN)", font=font(34, True), fill=TEXT)
    draw.text((60, 92), "สถาปัตยกรรมผสมผสานระหว่างการสกัดสัญญาณข่าวการเงินและแพตเทิร์นอนุกรมเวลาราคาหุ้น (T+1)", font=font(22), fill=MUTED)

    # Top Modality Card (News)
    draw_rounded_box(draw, (60, 155, 890, 460), CARD, "#93C5FD", radius=20, width=3)
    draw.text((88, 175), "Text Modality (Qualitative News Stream)", font=font(22, True), fill=BLUE)

    b_news = (88, 235, 345, 420)
    draw_rounded_box(draw, b_news, BLUE_LIGHT, BLUE, radius=14)
    draw_centered_lines(draw, b_news, [
        ("Financial News", font(22, True), TEXT),
        ("FNSPID Subset", font(18), MUTED),
        ("Yahoo Finance / NewsAPI", font(18), MUTED),
        ("(Chronological Aligned)", font(16), BLUE),
    ])

    b_finbert = (410, 222, 855, 315)
    draw_rounded_box(draw, b_finbert, "#F1F5F9", "#64748B", radius=14)
    draw_centered_lines(draw, b_finbert, [
        ("NLP Baseline: ProsusAI/finbert", font(20, True), TEXT),
        ("Sentiment Score (Pos / Neg / Neu) + Time-Decay", font(16), MUTED),
    ])

    b_llm = (410, 338, 855, 435)
    draw_rounded_box(draw, b_llm, BLUE_LIGHT, BLUE, radius=14)
    draw_centered_lines(draw, b_llm, [
        ("Proposed: LLM Feature Extractor", font(20, True), BLUE),
        ("Sentiment + Event/Risk Tagging (JSON Schema)", font(16), TEXT),
    ])

    draw_arrow(draw, 345, 300, 408, 270, BLUE)
    draw_arrow(draw, 345, 355, 408, 385, BLUE)

    # Bottom Modality Card (Price)
    draw_rounded_box(draw, (60, 500, 890, 775), CARD, "#5EEAD4", radius=20, width=3)
    draw.text((88, 520), "Numerical Modality (Quantitative Price Stream)", font=font(22, True), fill=TEAL)

    b_price = (88, 575, 390, 740)
    draw_rounded_box(draw, b_price, TEAL_LIGHT, TEAL, radius=14)
    draw_centered_lines(draw, b_price, [
        ("OHLCV + 8 Indicators", font(21, True), TEXT),
        ("Return, HL Range, Vol Z", font(17), MUTED),
        ("SMA5/20, RSI-14, MACD", font(17), MUTED),
        ("(Window W = 10 Days)", font(16), TEAL),
    ])

    b_cnn = (460, 575, 855, 740)
    draw_rounded_box(draw, b_cnn, TEAL_LIGHT, TEAL, radius=14)
    draw_centered_lines(draw, b_cnn, [
        ("1D-CNN Encoder (PriceCNN1D)", font(21, True), TEAL),
        ("2x Conv1d + BatchNorm + ReLU", font(17), TEXT),
        ("AdaptiveAvgPool1d -> 32-d Embedding", font(17), MUTED),
    ])

    draw_arrow(draw, 390, 657, 458, 657, TEAL)

    # Fusion + Output Card (Right)
    draw_rounded_box(draw, (950, 155, 1540, 775), CARD, "#F59E0B", radius=20, width=3)
    draw.text((980, 175), "Multimodal Fusion & Evaluation", font=font(22, True), fill=AMBER)

    b_fusion = (990, 250, 1500, 405)
    draw_rounded_box(draw, b_fusion, AMBER_LIGHT, AMBER, radius=16)
    draw_centered_lines(draw, b_fusion, [
        ("Multimodal Fusion Layer", font(24, True), TEXT),
        ("Concat [CNN Embedding (32-d) , Text Features]", font(18), MUTED),
        ("MLP Classifier (Linear -> ReLU -> Dropout)", font(18), MUTED),
    ])

    b_pred = (990, 445, 1500, 565)
    draw_rounded_box(draw, b_pred, "#ECFDF5", GREEN, radius=16)
    draw_centered_lines(draw, b_pred, [
        ("T+1 Stock Trend Prediction", font(22, True), GREEN),
        ("Binary Direction (Up / Down) on Chronological Test Set", font(17), TEXT),
    ])

    b_eval = (990, 605, 1500, 740)
    draw_rounded_box(draw, b_eval, "#F1F5F9", SLATE_DARK, radius=16)
    draw_centered_lines(draw, b_eval, [
        ("Ablation Study & Backtest", font(22, True), TEXT),
        ("CNN only vs. FinBERT/LLM only vs. CNN+LLM", font(17), MUTED),
        ("Metrics: Accuracy, Macro-F1, Return, Sharpe, MDD", font(17), BLUE),
    ])

    # Connecting left branches to Fusion
    draw_arrow(draw, 855, 270, 988, 305, "#64748B")
    draw_arrow(draw, 855, 385, 988, 345, BLUE)
    draw_arrow(draw, 855, 657, 988, 365, TEAL)

    draw_arrow(draw, 1245, 405, 1245, 443, AMBER)
    draw_arrow(draw, 1245, 565, 1245, 603, GREEN)

    draw.text((60, 825), "Note: Chronological / Walk-forward split prevents Look-ahead Leakage; dashed/offline caching reduces LLM cost.", font=font(18), fill=MUTED)
    img.save(FIG_DIR / "fig1_research_pipeline.png")


def make_nlp_benchmark_figure(results: dict):
    """Fig 2: NLP Baseline Comparison + Confusion Matrix (N=299)"""
    W, H = 1600, 900
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    n_test = results["test_rows"]
    seed = results["seed"]
    draw.text((60, 42), f"Preliminary NLP Baseline Evaluation (Financial PhraseBank, N={n_test}, seed={seed})", font=font(32, True), fill=TEXT)
    draw.text((60, 90), "เปรียบเทียบความแม่นยำ (Accuracy) และ Macro-F1 ของโมเดลพื้นฐานกับ ProsusAI/finbert", font=font(21), fill=MUTED)

    # Left Card: Bar Chart
    draw_rounded_box(draw, (60, 145, 1000, 825), CARD, BORDER, radius=20, width=2)
    draw.text((92, 170), "Accuracy vs. Macro-F1 Score (Test N=299)", font=font(24, True), fill=TEXT)

    # Legend
    draw.rectangle((660, 178, 686, 198), fill=BLUE)
    draw.text((696, 174), "Accuracy", font=font(18, True), fill=TEXT)
    draw.rectangle((810, 178, 836, 198), fill=TEAL)
    draw.text((846, 174), "Macro-F1", font=font(18, True), fill=TEXT)

    plot_x0, plot_y0, plot_x1, plot_y1 = 150, 240, 955, 690
    # Grid lines 0.0 to 1.0
    for pct in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        y = int(plot_y1 - pct * (plot_y1 - plot_y0))
        draw.line((plot_x0, y, plot_x1, y), fill="#E2E8F0", width=2)
        draw.text((95, y - 12), f"{pct:.1f}", font=font(17), fill=MUTED)
    draw.line((plot_x0, plot_y1, plot_x1, plot_y1), fill=SLATE_DARK, width=3)

    model_order = [
        ("Majority\n(neutral)", "Majority Baseline (neutral)"),
        ("Financial\nLexicon", "Financial Lexicon Baseline"),
        ("TF-IDF +\nMultinomial NB", "TF-IDF + Multinomial NB"),
        ("ProsusAI/\nfinbert", "ProsusAI/finbert (Zero-shot)"),
    ]

    group_w = (plot_x1 - plot_x0) / len(model_order)
    bar_w = 56
    gap = 12
    for idx, (short_lbl, key) in enumerate(model_order):
        m = results["models"][key]
        acc = m["accuracy"]
        f1 = m["macro_f1"]
        cx = plot_x0 + idx * group_w + group_w / 2

        # Accuracy bar
        ax0 = int(cx - bar_w - gap / 2)
        ax1 = int(cx - gap / 2)
        ay0 = int(plot_y1 - acc * (plot_y1 - plot_y0))
        draw.rounded_rectangle((ax0, ay0, ax1, plot_y1), radius=6, fill=BLUE)
        draw.text((ax0 + 2, ay0 - 28), f"{acc:.3f}", font=font(17, True), fill=BLUE)

        # Macro-F1 bar
        fx0 = int(cx + gap / 2)
        fx1 = int(cx + bar_w + gap / 2)
        fy0 = int(plot_y1 - f1 * (plot_y1 - plot_y0))
        draw.rounded_rectangle((fx0, fy0, fx1, plot_y1), radius=6, fill=TEAL)
        draw.text((fx0 + 2, fy0 - 28), f"{f1:.3f}", font=font(17, True), fill=TEAL)

        # X-axis label
        draw_centered_lines(draw, (int(cx - 85), plot_y1 + 14, int(cx + 85), plot_y1 + 80), [
            (line, font(18, idx == 3), TEXT) for line in short_lbl.split("\n")
        ], line_gap=4)

    draw.text((92, 775), "Note: Majority baseline achieves 0.595 Acc but only 0.249 Macro-F1 due to class imbalance (59.5% neutral).", font=font(16), fill=MUTED)

    # Right Card: Confusion Matrix for ProsusAI/finbert
    draw_rounded_box(draw, (1030, 145, 1540, 825), CARD, BORDER, radius=20, width=2)
    draw.text((1060, 170), "ProsusAI/finbert Confusion Matrix", font=font(24, True), fill=TEXT)
    draw.text((1060, 208), "Rows = True Label | Cols = Predicted", font=font(17), fill=MUTED)

    cm = results["models"]["ProsusAI/finbert (Zero-shot)"]["confusion_matrix"]
    classes = ["negative", "neutral", "positive"]
    short_c = ["Neg", "Neu", "Pos"]

    gx0, gy0 = 1140, 295
    cell = 115
    for j, sc in enumerate(short_c):
        draw_centered_lines(draw, (gx0 + j * cell, gy0 - 45, gx0 + (j + 1) * cell, gy0 - 5), [(f"Pred {sc}", font(18, True), TEXT)])

    max_val = max(cm[t][p] for t in classes for p in classes)
    for i, tc in enumerate(classes):
        draw_centered_lines(draw, (1045, gy0 + i * cell, gx0 - 10, gy0 + (i + 1) * cell), [(f"True\n{short_c[i]}", font(18, True), TEXT)])
        for j, pc in enumerate(classes):
            val = cm[tc][pc]
            x0, y0 = gx0 + j * cell + 4, gy0 + i * cell + 4
            x1, y1 = gx0 + (j + 1) * cell - 4, gy0 + (i + 1) * cell - 4
            if i == j:
                fill_col = "#1D4ED8" if val > 100 else "#3B82F6"
                txt_col = "#FFFFFF"
            else:
                fill_col = "#FEE2E2" if val >= 10 else "#F1F5F9"
                txt_col = RED if val >= 10 else TEXT
            draw.rounded_rectangle((x0, y0, x1, y1), radius=10, fill=fill_col, outline="#CBD5E1")
            draw_centered_lines(draw, (x0, y0, x1, y1), [(str(val), font(28, True), txt_col)])

    per_cls = results["models"]["ProsusAI/finbert (Zero-shot)"]["per_class"]
    draw.text((1060, 665), "Per-Class F1 (ProsusAI/finbert):", font=font(19, True), fill=TEXT)
    draw.text((1060, 700), f"• Negative (n={per_cls['negative']['support']}): F1 = {per_cls['negative']['f1']:.3f}", font=font(18), fill=TEXT)
    draw.text((1060, 732), f"• Neutral  (n={per_cls['neutral']['support']}): F1 = {per_cls['neutral']['f1']:.3f}", font=font(18), fill=TEXT)
    draw.text((1060, 764), f"• Positive (n={per_cls['positive']['support']}): F1 = {per_cls['positive']['f1']:.3f}", font=font(18), fill=TEXT)

    img.save(FIG_DIR / "fig2_nlp_baseline_benchmark.png")


def make_yfinance_figure(results: dict):
    """Fig 3: Live Market Data Evidence (Yahoo Finance News Sentiment + Price History)"""
    W, H = 1600, 900
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    draw.text((60, 42), "Live Market Data Evidence: Yahoo Finance (yfinance, Dec 2026)", font=font(32, True), fill=TEXT)
    draw.text((60, 90), "ตัวอย่างผลวิเคราะห์ข่าวจริง (30 บทความ, half_life=3.0 วัน) และข้อมูลราคาย้อนหลัง 1 เดือน (63 แถว)", font=font(21), fill=MUTED)

    # Left Card: Sentiment Compound Score by Ticker (Equal vs Time-Decay)
    draw_rounded_box(draw, (60, 145, 810, 835), CARD, BORDER, radius=20, width=2)
    draw.text((92, 170), "Aggregated News Sentiment (10 Articles / Ticker)", font=font(23, True), fill=TEXT)

    draw.rectangle((92, 218, 118, 238), fill="#94A3B8")
    draw.text((128, 214), "Equal Weight", font=font(17, True), fill=TEXT)
    draw.rectangle((290, 218, 316, 238), fill=BLUE)
    draw.text((326, 214), "Time-Decay (half_life=3.0d)", font=font(17, True), fill=TEXT)

    summaries = results["yfinance_sample_summary"]
    px0, py0, px1, py1 = 155, 275, 765, 680
    zero_y = (py0 + py1) // 2
    min_v, max_v = -0.4, 0.4
    for v in [-0.4, -0.2, 0.0, 0.2, 0.4]:
        y = int(zero_y - (v / max_v) * (zero_y - py0))
        draw.line((px0, y, px1, y), fill=SLATE_DARK if v == 0 else "#E2E8F0", width=3 if v == 0 else 2)
        draw.text((92, y - 11), f"{v:+.1f}", font=font(16), fill=MUTED)

    gw = (px1 - px0) / len(summaries)
    bw = 52
    for idx, row in enumerate(summaries):
        cx = px0 + idx * gw + gw / 2
        for j, (val, col) in enumerate([(row["equal_compound_avg"], "#94A3B8"), (row["time_decay_compound_avg"], BLUE)]):
            bx0 = int(cx - bw - 5) if j == 0 else int(cx + 5)
            bx1 = bx0 + bw
            y_val = int(zero_y - (val / max_v) * (zero_y - py0))
            top, bot = min(zero_y, y_val), max(zero_y, y_val)
            draw.rounded_rectangle((bx0, top, bx1, bot), radius=6, fill=col)
            lbl_y = top - 24 if val >= 0 else bot + 6
            draw.text((bx0 - 6, lbl_y), f"{val:+.4f}", font=font(15, True), fill=col)

        lbl = row["time_decay_label"].upper()
        lbl_col = GREEN if lbl == "POSITIVE" else (RED if lbl == "NEGATIVE" else MUTED)
        draw_centered_lines(draw, (int(cx - 95), py1 + 10, int(cx + 95), py1 + 98), [
            (row["ticker"], font(22, True), TEXT),
            (lbl, font(16, True), lbl_col),
            (f"{int(row['bull_ratio']*100)}% Bull / {int(row['bear_ratio']*100)}% Bear", font(14), MUTED),
        ], line_gap=3)

    draw.text((92, 790), "Source: data/yfinance_sample_summary.csv (fetched 2026-12-13 UTC via news_fetcher.py)", font=font(16), fill=MUTED)

    # Right Card: Normalized Price Trajectory (1-Month Close Price % Change)
    draw_rounded_box(draw, (840, 145, 1540, 835), CARD, BORDER, radius=20, width=2)
    draw.text((872, 170), "1-Month Price Return Trajectory (2026-11-12 to 12-11)", font=font(23, True), fill=TEXT)

    prices_df = pd.read_csv(DATA_DIR / "sample_yfinance_prices.csv")
    prices_df["DateShort"] = prices_df["Date"].str.slice(0, 10)
    ticker_colors = {"AAPL": BLUE, "MSFT": TEAL, "NVDA": AMBER}

    lx0, ly0, lx1, ly1 = 935, 275, 1495, 680
    # Compute % return from first day
    series_map = {}
    all_rets = []
    for t in ["AAPL", "MSFT", "NVDA"]:
        sub = prices_df[prices_df["ticker"] == t].sort_values("DateShort").reset_index(drop=True)
        rets = ((sub["Close"] / sub["Close"].iloc[0]) - 1.0) * 100.0
        series_map[t] = (sub["DateShort"].tolist(), rets.tolist(), sub["Close"].iloc[-1])
        all_rets.extend(rets.tolist())

    r_min = min(-25.0, (min(all_rets) // 5) * 5 - 5)
    r_max = max(5.0, (max(all_rets) // 5) * 5 + 5)
    # Grid every 5%
    pct = int(r_min)
    while pct <= int(r_max):
        y = int(ly1 - ((pct - r_min) / (r_max - r_min)) * (ly1 - ly0))
        draw.line((lx0, y, lx1, y), fill=SLATE_DARK if pct == 0 else "#E2E8F0", width=2 if pct == 0 else 1)
        draw.text((865, y - 10), f"{pct:+d}%", font=font(15), fill=MUTED)
        pct += 5

    # Plot lines + legend
    leg_x = 872
    for t, col in ticker_colors.items():
        dates, rets, last_close = series_map[t]
        pts = []
        for i, val in enumerate(rets):
            x = int(lx0 + (i / max(len(rets) - 1, 1)) * (lx1 - lx0))
            y = int(ly1 - ((val - r_min) / (r_max - r_min)) * (ly1 - ly0))
            pts.append((x, y))
        draw.line(pts, fill=col, width=4)
        for pt in pts[-1:]:
            draw.ellipse((pt[0] - 6, pt[1] - 6, pt[0] + 6, pt[1] + 6), fill=col)

        draw.rectangle((leg_x, 220, leg_x + 18, 238), fill=col)
        draw.text((leg_x + 25, 215), f"{t} (${last_close:.2f}, {rets[-1]:+.1f}%)", font=font(15, True), fill=TEXT)
        leg_x += 216

    sample_dates = series_map["AAPL"][0]
    for pos, idx in [(lx0, 0), ((lx0 + lx1) // 2, len(sample_dates) // 2), (lx1 - 85, len(sample_dates) - 1)]:
        draw.text((pos, ly1 + 14), sample_dates[idx], font=font(16), fill=MUTED)

    draw.text((872, 745), "Note: 21 trading days per ticker (total 63 rows). Used to test PriceCNN1D", font=font(16), fill=MUTED)
    draw.text((872, 772), "sliding windows & feature alignment before scaling to FNSPID multi-year data.", font=font(16), fill=MUTED)

    img.save(FIG_DIR / "fig3_yfinance_sample_sentiment.png")


def make_risks_infographic():
    """Fig 4: Infographic ความเสี่ยงและแผนสำรอง (Risks & Mitigation Strategy)"""
    W, H = 1600, 900
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    draw.text((60, 40), "ความเสี่ยงและแผนสำรอง (Risks & Mitigation Strategy)", font=font(34, True), fill=TEXT)
    draw.text((60, 92), "มาตรการควบคุมความถูกต้องเชิงวิชาการและความเป็นไปได้ของโครงงาน Multimodal LLM + 1D-CNN", font=font(21), fill=MUTED)

    # Column Headers
    draw_rounded_box(draw, (60, 142, 650, 186), "#FEE2E2", RED, radius=10, width=2)
    draw_centered_lines(draw, (60, 142, 650, 186), [("ความเสี่ยงที่อาจเกิดขึ้น (Risk)", font(20, True), RED)])

    draw_rounded_box(draw, (740, 142, 1540, 186), "#DCFCE7", GREEN, radius=10, width=2)
    draw_centered_lines(draw, (740, 142, 1540, 186), [("แผนสำรองและการป้องกัน (Mitigation Plan)", font(20, True), GREEN)])

    items = [
        {
            "num": "01",
            "tag": "Leakage",
            "risk_title": "LLM Leakage (ใช้ความรู้ในอนาคต)",
            "risk_sub": "โมเดลอาจจำผลราคาหรือเหตุการณ์ในอดีตมาตอบเกินจริง",
            "mit_title": "ให้ LLM เห็นเฉพาะข่าววันนั้น + ทดสอบหลัง Cutoff",
            "mit_sub": "สกัดเฉพาะ Sentiment & Event/Risk จากข้อความรายวัน ไม่ส่งราคาอนาคต และแยก Test ช่วงเวลาใหม่",
            "accent": RED,
            "accent_bg": "#FEF2F2",
        },
        {
            "num": "02",
            "tag": "Compute",
            "risk_title": "ค่า API / เวลาประมวลผลสูง",
            "risk_sub": "การเรียก LLM กับข่าวจำนวนมากอาจเกินงบหรือเวลาใน 1 เทอม",
            "mit_title": "จำกัด 5–10 หุ้น + แคชผล หรือใช้ Open-Weight LLM",
            "mit_sub": "คัดหุ้นกลุ่มเป้าหมาย สกัดฟีเจอร์ครั้งเดียวแล้วบันทึกลงไฟล์ (Cache) เพื่อไม่ต้องรันซ้ำทุกรอบที่เทรน",
            "accent": AMBER,
            "accent_bg": "#FFFBEB",
        },
        {
            "num": "03",
            "tag": "Data Quality",
            "risk_title": "ข้อมูลไม่สมดุล / ข่าวซ้ำ",
            "risk_sub": "คลาสไม่เท่ากันหรือข่าวเผยแพร่ซ้ำทำให้โมเดลลำเอียง",
            "mit_title": "Deduplication + Weighted CE + รายงาน Macro-F1",
            "mit_sub": "ตัดข่าวซ้ำก่อนเทรน ถ่วงน้ำหนักคลาสน้อยใน Cross-Entropy และใช้ Macro-F1 เป็นเกณฑ์หลัก",
            "accent": BLUE,
            "accent_bg": "#EFF6FF",
        },
        {
            "num": "04",
            "tag": "Missing Data",
            "risk_title": "ข่าวบางวันหายไป (Missing News)",
            "risk_sub": "บางวันเทรดไม่มีข่าวใหม่ ทำให้ฟีเจอร์ฝั่งข้อความขาดช่วง",
            "mit_title": "Time-Decay Weighting + ตัวแปร has_news Flag",
            "mit_sub": "ลดทอนน้ำหนักข่าววันก่อนหน้าตามเวลา และส่ง has_news flag ให้ Fusion Layer ปรับน้ำหนักไปที่ CNN",
            "accent": TEAL,
            "accent_bg": "#F0FDFA",
        },
    ]

    row_y0 = 204
    row_h = 138
    row_gap = 18

    for idx, it in enumerate(items):
        y0 = row_y0 + idx * (row_h + row_gap)
        y1 = y0 + row_h
        cy = (y0 + y1) // 2

        # Left: Risk card
        draw_rounded_box(draw, (60, y0, 650, y1), CARD, BORDER, radius=16, width=2)
        # Number badge (cleanly centered)
        badge = (82, y0 + 26, 166, y1 - 26)
        draw_rounded_box(draw, badge, it["accent_bg"], it["accent"], radius=14, width=2)
        draw.text((124, (badge[1] + badge[3]) // 2 - 4), it["num"], font=font(30, True), fill=it["accent"], anchor="mm")

        # Category pill on top-right of risk card
        tag_fnt = font(13, True)
        tbb = draw.textbbox((0, 0), it["tag"], font=tag_fnt)
        pw = (tbb[2] - tbb[0]) + 20
        px1, py0 = 632, y0 + 18
        px0, py1 = px1 - pw, py0 + 26
        draw_rounded_box(draw, (px0, py0, px1, py1), it["accent_bg"], it["accent"], radius=12, width=1)
        draw.text(((px0 + px1) // 2, (py0 + py1) // 2 - 1), it["tag"], font=tag_fnt, fill=it["accent"], anchor="mm")

        draw.text((186, y0 + 28), it["risk_title"], font=font(21, True), fill=TEXT)
        draw.text((186, y0 + 70), it["risk_sub"], font=font(17), fill=MUTED)

        # Connector Arrow
        draw_arrow(draw, 656, cy, 732, cy, it["accent"], width=5)

        # Right: Mitigation card
        draw_rounded_box(draw, (740, y0, 1540, y1), CARD, "#86EFAC", radius=16, width=2)
        # Left accent strip
        draw.rounded_rectangle((740, y0, 756, y1), radius=8, fill=GREEN)
        draw.text((778, y0 + 26), it["mit_title"], font=font(22, True), fill=TEXT)
        draw.text((778, y0 + 68), it["mit_sub"], font=font(17), fill=MUTED)

    draw.text((60, 840), "Multimodal Stock Trend Forecasting (LLM + 1D-CNN)  |  เกณฑ์โครงงานวิจัย 1 ภาคการศึกษา", font=font(17), fill=MUTED)
    img.save(FIG_DIR / "fig4_risks_and_mitigation.png")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    results = json.loads((DATA_DIR / "preliminary_results.json").read_text(encoding="utf-8"))
    make_pipeline_figure()
    make_nlp_benchmark_figure(results)
    make_yfinance_figure(results)
    make_risks_infographic()
    print("Generated 4 figures in", FIG_DIR)


if __name__ == "__main__":
    main()
