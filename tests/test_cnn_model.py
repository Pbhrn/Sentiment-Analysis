"""
tests/test_cnn_model.py
Unit tests สำหรับโมดูล 1D-CNN และ MultimodalStockClassifier
"""
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.cnn_multimodal import (  # noqa: E402
    FEATURE_COLS,
    MultimodalStockClassifier,
    build_chronological_windows,
    compute_technical_indicators,
)


def make_synthetic_ohlcv(n: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    close = 100.0 + np.cumsum(rng.normal(0.0, 1.0, size=n))
    return pd.DataFrame({
        "Date": pd.date_range("2026-01-01", periods=n, freq="B"),
        "Open": close - 0.5,
        "High": close + 1.0,
        "Low": close - 1.0,
        "Close": close,
        "Volume": rng.integers(1_000_000, 5_000_000, size=n),
    })


class TestCNNMultimodal(unittest.TestCase):
    def test_indicators_and_windows_shapes(self):
        df = make_synthetic_ohlcv(30)
        ind_df = compute_technical_indicators(df)
        for col in FEATURE_COLS:
            self.assertIn(col, ind_df.columns)
            self.assertFalse(ind_df[col].isna().any())

        text_feats = np.zeros((len(ind_df), 8), dtype=np.float32)
        x_price, x_text, y = build_chronological_windows(ind_df, text_feats, window_size=10)
        # 30 แถว - 1 (ไม่มี T+1) - 10 + 1 = 20 ตัวอย่าง
        self.assertEqual(tuple(x_price.shape), (20, len(FEATURE_COLS), 10))
        self.assertEqual(tuple(x_text.shape), (20, 8))
        self.assertEqual(tuple(y.shape), (20,))

    def test_ablation_modes_forward_pass(self):
        df = make_synthetic_ohlcv(25)
        ind_df = compute_technical_indicators(df)
        text_feats = np.ones((len(ind_df), 6), dtype=np.float32)
        x_price, x_text, _ = build_chronological_windows(ind_df, text_feats, window_size=5)

        for mode in ("multimodal", "cnn_only", "text_only"):
            model = MultimodalStockClassifier(text_dim=6, mode=mode)
            model.eval()
            with torch.no_grad():
                logits = model(x_price, x_text)
            self.assertEqual(tuple(logits.shape), (len(x_price), 2))
            self.assertFalse(torch.isnan(logits).any())

    def test_sample_yfinance_prices_if_present(self):
        csv_path = ROOT / "data" / "sample_yfinance_prices.csv"
        if not csv_path.exists():
            self.skipTest("sample_yfinance_prices.csv not present")
        df = pd.read_csv(csv_path)
        aapl = df[df["ticker"] == "AAPL"].sort_values("Date").reset_index(drop=True)
        ind_df = compute_technical_indicators(aapl)
        x_price, x_text, y = build_chronological_windows(ind_df, window_size=10)
        model = MultimodalStockClassifier(text_dim=1, mode="multimodal")
        model.eval()
        with torch.no_grad():
            logits = model(x_price, x_text)
        self.assertEqual(logits.shape[0], len(y))
        self.assertEqual(logits.shape[1], 2)


if __name__ == "__main__":
    unittest.main()
