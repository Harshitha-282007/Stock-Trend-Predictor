from __future__ import annotations

from typing import Final

import pandas as pd
import yfinance as yf


REQUIRED_PRICE_COLUMNS: Final = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]


def download_stock_data(symbol: str, period: str) -> pd.DataFrame:
    data = yf.download(symbol, period=period, progress=False, auto_adjust=False)

    if data.empty:
        raise ValueError(f"No data returned for symbol '{symbol}' with period '{period}'.")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data.reset_index()
    if "Date" not in data.columns:
        raise ValueError("Downloaded data does not contain a Date column.")

    missing_columns = [column for column in REQUIRED_PRICE_COLUMNS if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Missing expected columns: {missing_columns}")

    return data
