"""
scripts/run_preliminary_eval.py
การทดลองเบื้องต้นบนข้อมูลชุดเล็ก (Preliminary Evaluation) แบบ Offline Reproducible:
1. เปรียบเทียบ Baseline 3 แบบ (Majority, Financial Lexicon, TF-IDF + Multinomial NB)
   กับโมเดล ProsusAI/finbert บนชุดทดสอบแบบ Stratified (N=300, seed=42) จาก Financial PhraseBank
2. ทดสอบ Pipeline ข่าวจริงจาก Yahoo Finance (AAPL, NVDA, MSFT)
   เปรียบเทียบการรวมคะแนนแบบ Equal Weight vs. Time-Decay Weight (half_life=3.0 วัน)
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from pathlib import Path
import sys
import json
import math
import re
from collections import Counter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sentiment_engine import analyze_sentiment, aggregate_scores  # noqa: E402

DATA_DIR = ROOT / "data"
LABELS = ["negative", "neutral", "positive"]
SEED = 42

POS_WORDS = {
    "increase", "increased", "increases", "growth", "grew", "grow", "profit",
    "profits", "profitable", "gain", "gains", "rise", "rose", "rises", "rising",
    "up", "higher", "high", "strong", "stronger", "improve", "improved",
    "improvement", "expand", "expanded", "expansion", "surged", "surge", "beat",
    "positive", "win", "won", "contract", "agreement", "record", "exceeded",
    "dividend", "awarded", "order", "orders", "boost", "boosted", "success",
}
NEG_WORDS = {
    "decrease", "decreased", "decreases", "loss", "losses", "decline", "declined",
    "declining", "drop", "dropped", "fall", "fell", "falling", "down", "lower",
    "weak", "weaker", "cut", "cuts", "cutting", "layoff", "layoffs", "negative",
    "warn", "warning", "debt", "risk", "deficit", "shrink", "shrank", "miss",
    "missed", "slump", "slumped", "hurt", "litigation", "fine", "fined",
    "bankruptcy", "closure", "closed", "suspended", "delay", "delayed",
}
NEGATIONS = {"not", "no", "never", "neither", "without", "hardly", "barely"}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z]{2,}", text.lower())


def stratified_split(df: pd.DataFrame, test_size: int = 300, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """แบ่ง Train / Sample Test แบบ Stratified คงสัดส่วนแต่ละคลาส"""
    rng = np.random.default_rng(seed)
    test_indices = []
    total = len(df)
    for label in LABELS:
        idx = df.index[df["label"] == label].to_numpy()
        n_take = max(1, round(test_size * len(idx) / total))
        chosen = rng.choice(idx, size=n_take, replace=False)
        test_indices.extend(chosen.tolist())

    test_df = df.loc[test_indices].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    train_df = df.drop(index=test_indices).reset_index(drop=True)
    return train_df, test_df


def predict_majority(texts: list[str], majority_label: str = "neutral") -> list[str]:
    return [majority_label] * len(texts)


def predict_lexicon(texts: list[str]) -> list[str]:
    """Financial Lexicon Baseline พร้อมการกลับขั้วคำปฏิเสธในหน้าต่าง 2 คำ"""
    preds = []
    for text in texts:
        tokens = tokenize(text)
        score = 0
        for i, tok in enumerate(tokens):
            window = tokens[max(0, i - 2):i]
            inverted = any(w in NEGATIONS for w in window)
            if tok in POS_WORDS:
                score += -1 if inverted else 1
            elif tok in NEG_WORDS:
                score += 1 if inverted else -1
        if score > 0:
            preds.append("positive")
        elif score < 0:
            preds.append("negative")
        else:
            preds.append("neutral")
    return preds


def predict_tfidf_nb(train_df: pd.DataFrame, test_texts: list[str], alpha: float = 1.0) -> list[str]:
    """Classical ML Baseline: Unigram TF-IDF + Multinomial Naive Bayes (Pure NumPy)"""
    train_tokens = [tokenize(t) for t in train_df["sentence"]]
    doc_freq = Counter()
    for toks in train_tokens:
        doc_freq.update(set(toks))

    vocab = [w for w, df_cnt in doc_freq.items() if df_cnt >= 2]
    word2idx = {w: i for i, w in enumerate(vocab)}
    n_docs = len(train_tokens)
    idf = np.array([math.log((1 + n_docs) / (1 + doc_freq[w])) + 1.0 for w in vocab])

    def vectorize(tokens_list: list[list[str]]) -> np.ndarray:
        mat = np.zeros((len(tokens_list), len(vocab)), dtype=np.float64)
        for row_i, toks in enumerate(tokens_list):
            counts = Counter(w for w in toks if w in word2idx)
            if not counts:
                continue
            for w, c in counts.items():
                mat[row_i, word2idx[w]] = (1.0 + math.log(c)) * idf[word2idx[w]]
            norm = np.linalg.norm(mat[row_i])
            if norm > 0:
                mat[row_i] /= norm
        return mat

    X_train = vectorize(train_tokens)
    y_train = train_df["label"].to_numpy()

    log_priors = {}
    log_likelihoods = {}
    for cls in LABELS:
        mask = (y_train == cls)
        log_priors[cls] = math.log(mask.sum() / n_docs)
        feat_sum = X_train[mask].sum(axis=0) + alpha
        log_likelihoods[cls] = np.log(feat_sum / feat_sum.sum())

    X_test = vectorize([tokenize(t) for t in test_texts])
    scores = np.column_stack([X_test @ log_likelihoods[cls] + log_priors[cls] for cls in LABELS])
    return [LABELS[int(i)] for i in np.argmax(scores, axis=1)]


def compute_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    """คำนวณ Accuracy, Macro-F1, Per-class F1 และ Confusion Matrix"""
    n = len(y_true)
    correct = sum(t == p for t, p in zip(y_true, y_pred))
    accuracy = correct / n if n else 0.0

    per_class = {}
    f1s = []
    for cls in LABELS:
        tp = sum(t == cls and p == cls for t, p in zip(y_true, y_pred))
        fp = sum(t != cls and p == cls for t, p in zip(y_true, y_pred))
        fn = sum(t == cls and p != cls for t, p in zip(y_true, y_pred))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_class[cls] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": sum(t == cls for t in y_true),
        }
        f1s.append(f1)

    cm = {
        t_cls: {p_cls: sum(t == t_cls and p == p_cls for t, p in zip(y_true, y_pred)) for p_cls in LABELS}
        for t_cls in LABELS
    }
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def evaluate_yfinance_sample() -> list[dict]:
    """วิเคราะห์ข่าวจริงจาก Yahoo Finance และเทียบ Equal Weight vs Time-Decay"""
    news_path = DATA_DIR / "sample_yfinance_news.csv"
    df = pd.read_csv(news_path)
    sentiments = analyze_sentiment(df["full_text"].fillna("").tolist())

    for key in ["label", "positive", "negative", "neutral", "compound"]:
        df[f"finbert_{key}"] = [s[key] for s in sentiments]
    df.to_csv(DATA_DIR / "sample_yfinance_scored.csv", index=False, encoding="utf-8-sig")

    summaries = []
    for ticker, grp in df.groupby("ticker"):
        s_list = [
            {"label": r["finbert_label"], "compound": r["finbert_compound"]}
            for _, r in grp.iterrows()
        ]
        eq = aggregate_scores(s_list, weights=None)
        td = aggregate_scores(s_list, weights=grp["time_decay_weight"].tolist())
        summaries.append({
            "ticker": ticker,
            "news_count": eq["news_count"],
            "equal_compound_avg": eq["compound_avg"],
            "equal_label": eq["overall_label"],
            "time_decay_compound_avg": td["compound_avg"],
            "time_decay_label": td["overall_label"],
            "bull_ratio": td["bull_ratio"],
            "bear_ratio": td["bear_ratio"],
        })

    pd.DataFrame(summaries).to_csv(DATA_DIR / "yfinance_sample_summary.csv", index=False, encoding="utf-8-sig")
    return summaries


def main() -> None:
    fpb_df = pd.read_csv(DATA_DIR / "fpb_50agree.csv")
    train_df, test_df = stratified_split(fpb_df, test_size=300, seed=SEED)
    test_texts = test_df["sentence"].tolist()
    y_true = test_df["label"].tolist()

    print(f"Dataset: fpb_50agree ({len(fpb_df)} total) -> Train={len(train_df)}, Sample Test={len(test_df)}")
    print(f"Test distribution: {test_df['label'].value_counts().to_dict()}")

    finbert_out = analyze_sentiment(test_texts)
    predictions = {
        "Majority Baseline (neutral)": predict_majority(test_texts),
        "Financial Lexicon Baseline": predict_lexicon(test_texts),
        "TF-IDF + Multinomial NB": predict_tfidf_nb(train_df, test_texts),
        "ProsusAI/finbert (Zero-shot)": [r["label"] for r in finbert_out],
    }

    results = {}
    print("\n=== Preliminary Benchmark Results (N=300 Stratified Sample) ===")
    for name, y_pred in predictions.items():
        m = compute_metrics(y_true, y_pred)
        results[name] = m
        print(
            f"{name:32s} | Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f} "
            f"| F1(neg={m['per_class']['negative']['f1']:.3f}, "
            f"neu={m['per_class']['neutral']['f1']:.3f}, "
            f"pos={m['per_class']['positive']['f1']:.3f})"
        )

    print("\n=== ProsusAI/finbert Confusion Matrix (rows=true, cols=pred) ===")
    cm_df = pd.DataFrame(results["ProsusAI/finbert (Zero-shot)"]["confusion_matrix"]).T
    print(cm_df)

    yf_summary = evaluate_yfinance_sample()
    print("\n=== Yahoo Finance Live News Sample Summary (half_life=3.0d) ===")
    print(pd.DataFrame(yf_summary).to_string(index=False))

    payload = {
        "dataset": "fpb_50agree",
        "total_rows": len(fpb_df),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "seed": SEED,
        "test_distribution": test_df["label"].value_counts().to_dict(),
        "models": results,
        "yfinance_sample_summary": yf_summary,
    }
    out_json = DATA_DIR / "preliminary_results.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full results to {out_json}")


if __name__ == "__main__":
    main()
