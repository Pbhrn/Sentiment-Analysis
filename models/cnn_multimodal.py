"""
models/cnn_multimodal.py
โครงร่างสถาปัตยกรรมฝั่งข้อมูลราคา (1D-CNN) และชั้นรวมผลแบบ Multimodal (CNN + Text/LLM Features)
สำหรับทำนายทิศทางราคาหุ้นระยะสั้น (T+1)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


FEATURE_COLS = [
    "return_1d",
    "hl_range",
    "oc_change",
    "volume_z",
    "sma5_ratio",
    "sma20_ratio",
    "rsi_14",
    "macd_diff",
]


def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    คำนวณฟีเจอร์อนุกรมเวลาราคาและอินดิเคเตอร์ทางเทคนิคจาก OHLCV
    ข้อมูลต้องเรียงตามวันที่จากอดีตไปปัจจุบันเพื่อป้องกัน Look-ahead leakage
    """
    out = df.copy()
    close = out["Close"].astype(float)
    high = out["High"].astype(float)
    low = out["Low"].astype(float)
    open_p = out["Open"].astype(float)
    vol = out["Volume"].astype(float)

    out["return_1d"] = close.pct_change().fillna(0.0)
    out["hl_range"] = ((high - low) / close.replace(0.0, np.nan)).fillna(0.0)
    out["oc_change"] = ((close - open_p) / open_p.replace(0.0, np.nan)).fillna(0.0)

    vol_mean = vol.rolling(20, min_periods=1).mean()
    vol_std = vol.rolling(20, min_periods=1).std().replace(0.0, 1.0).fillna(1.0)
    out["volume_z"] = ((vol - vol_mean) / vol_std).fillna(0.0)

    sma5 = close.rolling(5, min_periods=1).mean()
    sma20 = close.rolling(20, min_periods=1).mean()
    out["sma5_ratio"] = (close / sma5 - 1.0).fillna(0.0)
    out["sma20_ratio"] = (close / sma20 - 1.0).fillna(0.0)

    # RSI (14 วัน) ปรับสเกลให้อยู่ในช่วง [-1, 1]
    delta = close.diff().fillna(0.0)
    gain = delta.clip(lower=0.0).rolling(14, min_periods=1).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14, min_periods=1).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    out["rsi_14"] = ((rsi.fillna(50.0) - 50.0) / 50.0).clip(-1.0, 1.0)

    # MACD Histogram Normalized
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    out["macd_diff"] = ((macd - signal) / close.replace(0.0, np.nan)).fillna(0.0)

    # เป้าหมาย T+1: 1 = ราคาปิดวันถัดไปสูงกว่าวันนี้, 0 = ไม่สูงกว่า
    out["target_up_t1"] = (close.shift(-1) > close).astype(int)
    return out


def build_chronological_windows(
    price_df: pd.DataFrame,
    text_features: np.ndarray | None = None,
    window_size: int = 10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    สร้างหน้าต่างข้อมูล (Sliding Window) ตามลำดับเวลาสำหรับเทรน 1D-CNN และ Multimodal

    Args:
        price_df: DataFrame ที่ผ่าน compute_technical_indicators() แล้ว
        text_features: เวกเตอร์ฟีเจอร์จาก LLM/FinBERT ขนาด (N, text_dim) หากไม่ส่งจะใช้ศูนย์
        window_size: จำนวนวันย้อนหลังต่อ 1 ตัวอย่าง (default=10 วันเทรด)

    Returns:
        x_price: Tensor รูปทรง (samples, num_features, window_size)
        x_text: Tensor รูปทรง (samples, text_dim)
        y: Tensor รูปทรง (samples,)
    """
    feat_matrix = price_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    targets = price_df["target_up_t1"].to_numpy(dtype=np.int64)
    n = len(price_df)

    if text_features is None:
        text_features = np.zeros((n, 1), dtype=np.float32)
    elif len(text_features) != n:
        raise ValueError(f"text_features rows ({len(text_features)}) must match price_df ({n})")

    # ตัดแถวสุดท้ายออกเพราะไม่มีเฉลย T+1
    max_end = n - 1
    if max_end < window_size:
        raise ValueError(f"Need at least {window_size + 1} rows to build windows, got {n}")

    x_price_list, x_text_list, y_list = [], [], []
    for end_idx in range(window_size - 1, max_end):
        start_idx = end_idx - window_size + 1
        # PyTorch Conv1d ใช้รูปแบบ (channels, sequence_length)
        window = feat_matrix[start_idx : end_idx + 1].T
        x_price_list.append(window)
        x_text_list.append(text_features[end_idx])
        y_list.append(targets[end_idx])

    return (
        torch.tensor(np.stack(x_price_list), dtype=torch.float32),
        torch.tensor(np.stack(x_text_list), dtype=torch.float32),
        torch.tensor(np.array(y_list), dtype=torch.long),
    )


class PriceCNN1D(nn.Module):
    """ตัวสกัดแพตเทิร์นราคาจากข้อมูล OHLCV + Technical Indicators ด้วย 1D-CNN"""

    def __init__(self, in_channels: int = len(FEATURE_COLS), emb_dim: int = 32, dropout: float = 0.2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, emb_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(emb_dim),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_price: torch.Tensor) -> torch.Tensor:
        # x_price: (batch, in_channels, window_size) -> (batch, emb_dim)
        h = self.encoder(x_price).squeeze(-1)
        return self.dropout(h)


class MultimodalStockClassifier(nn.Module):
    """
    สถาปัตยกรรมผสมผสาน (Multimodal Fusion):
    รวม Embedding จาก 1D-CNN กับฟีเจอร์ข่าว (Sentiment + Event/Risk จาก LLM หรือ FinBERT)
    รองรับโหมด ablation: 'multimodal', 'cnn_only', หรือ 'text_only'
    """

    def __init__(
        self,
        in_channels: int = len(FEATURE_COLS),
        text_dim: int = 8,
        cnn_emb_dim: int = 32,
        num_classes: int = 2,
        mode: str = "multimodal",
        dropout: float = 0.25,
    ):
        super().__init__()
        if mode not in {"multimodal", "cnn_only", "text_only"}:
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode
        self.cnn = PriceCNN1D(in_channels=in_channels, emb_dim=cnn_emb_dim, dropout=dropout)

        if mode == "multimodal":
            fusion_dim = cnn_emb_dim + text_dim
        elif mode == "cnn_only":
            fusion_dim = cnn_emb_dim
        else:
            fusion_dim = text_dim

        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes),
        )

    def forward(self, x_price: torch.Tensor, x_text: torch.Tensor | None = None) -> torch.Tensor:
        if self.mode == "cnn_only":
            fused = self.cnn(x_price)
        elif self.mode == "text_only":
            if x_text is None:
                raise ValueError("x_text is required in text_only mode")
            fused = x_text
        else:
            if x_text is None:
                raise ValueError("x_text is required in multimodal mode")
            price_emb = self.cnn(x_price)
            fused = torch.cat([price_emb, x_text], dim=-1)
        return self.head(fused)
