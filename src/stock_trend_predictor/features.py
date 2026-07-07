from __future__ import annotations

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "Daily_Return",
    "MA5",
    "MA20",
    "MA5_to_MA20",
    "Price_to_MA20",
    "Lag1_Return",
    "Lag2_Return",
    "Lag3_Return",
    "Volatility_5d",
    "Volume_Change",
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "MACD_Hist",
    "ATR_14",
    "Volume_Ratio",
    "ROC_10",
    "BB_Position",
    "High_Low_Range",
]


def _relative_strength_index(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    average_gain = gain.rolling(window=window).mean()
    average_loss = loss.rolling(window=window).mean()

    relative_strength = average_gain / average_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + relative_strength))
    # When average_loss is 0 (pure uptrend), RSI should be 100, not NaN.
    rsi = rsi.where(average_loss != 0, 100.0)
    return rsi


def _average_true_range(frame: pd.DataFrame, window: int = 14) -> pd.Series:
    prev_close = frame["Close"].shift(1)
    true_range = pd.concat(
        [
            frame["High"] - frame["Low"],
            (frame["High"] - prev_close).abs(),
            (frame["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(window=window).mean()
    return atr


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    frame = data.copy().sort_values("Date").reset_index(drop=True)

    # --- Core price/return features ---
    frame["Daily_Return"] = frame["Close"].pct_change()
    frame["MA5"] = frame["Close"].rolling(window=5).mean()
    frame["MA20"] = frame["Close"].rolling(window=20).mean()
    frame["MA5_to_MA20"] = frame["MA5"] / frame["MA20"] - 1
    frame["Price_to_MA20"] = frame["Close"] / frame["MA20"] - 1

    frame["Lag1_Return"] = frame["Daily_Return"].shift(1)
    frame["Lag2_Return"] = frame["Daily_Return"].shift(2)
    frame["Lag3_Return"] = frame["Daily_Return"].shift(3)

    frame["Volatility_5d"] = frame["Daily_Return"].rolling(window=5).std()

    # Volume_Change: guard against div-by-zero volume producing inf
    frame["Volume_Change"] = frame["Volume"].pct_change()
    frame["Volume_Change"] = frame["Volume_Change"].replace([np.inf, -np.inf], np.nan)

    frame["RSI_14"] = _relative_strength_index(frame["Close"], window=14)

    # --- MACD family ---
    ema_12 = frame["Close"].ewm(span=12, adjust=False).mean()
    ema_26 = frame["Close"].ewm(span=26, adjust=False).mean()
    frame["MACD"] = ema_12 - ema_26
    frame["MACD_Signal"] = frame["MACD"].ewm(span=9, adjust=False).mean()
    frame["MACD_Hist"] = frame["MACD"] - frame["MACD_Signal"]

    # --- Volatility (range-based, captures gaps) ---
    frame["ATR_14"] = _average_true_range(frame, window=14)

    # --- Volume confirmation ---
    volume_ma5 = frame["Volume"].rolling(window=5).mean()
    frame["Volume_Ratio"] = frame["Volume"] / volume_ma5.replace(0, np.nan)

    # --- Medium-term momentum ---
    frame["ROC_10"] = frame["Close"].pct_change(periods=10)
    frame["ROC_10"] = frame["ROC_10"].replace([np.inf, -np.inf], np.nan)

    # --- Bollinger %B: position of price within its 20-day volatility band ---
    rolling_std_20 = frame["Close"].rolling(window=20).std()
    bb_upper = frame["MA20"] + 2 * rolling_std_20
    bb_lower = frame["MA20"] - 2 * rolling_std_20
    bb_range = bb_upper - bb_lower
    frame["BB_Position"] = (frame["Close"] - bb_lower) / bb_range.replace(0, np.nan)

    frame["High_Low_Range"] = (frame["High"] - frame["Low"]) / frame["Close"]

    frame["Target"] = (frame["Close"].shift(-1) > frame["Close"]).astype(int)

    engineered = frame.dropna().reset_index(drop=True)
    selected_columns = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"] + FEATURE_COLUMNS + ["Target"]
    return engineered[selected_columns]