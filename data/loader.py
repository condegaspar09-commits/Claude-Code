"""
Data loading with local parquet cache.
Downloads OHLCV daily data via yfinance; caches per ticker to avoid
re-fetching on every run.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import yfinance as yf

CACHE_DIR = Path(__file__).parent.parent / ".cache"


def _cache_path(ticker: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{ticker}.parquet"


def _load_from_cache(ticker: str) -> Optional[pd.DataFrame]:
    path = _cache_path(ticker)
    if path.exists():
        return pd.read_parquet(path)
    return None


def _save_to_cache(ticker: str, df: pd.DataFrame) -> None:
    df.to_parquet(_cache_path(ticker))


def fetch_ticker(
    ticker: str,
    start: str,
    end: str,
    force_download: bool = False,
) -> pd.DataFrame:
    """
    Return daily OHLCV for `ticker` between `start` and `end` (inclusive).
    Uses local parquet cache; downloads only if cache is missing or stale
    (cache does not cover the requested range) or `force_download` is True.
    """
    cached = None if force_download else _load_from_cache(ticker)

    need_download = cached is None
    if cached is not None:
        cached_start = cached.index.min()
        cached_end = cached.index.max()
        req_start = pd.Timestamp(start)
        req_end = pd.Timestamp(end)
        # Re-download if requested range extends beyond cached range
        if req_start < cached_start or req_end > cached_end:
            need_download = True
        else:
            return cached.loc[start:end].copy()

    if need_download:
        raw = yf.download(
            ticker,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
        )
        if raw.empty:
            raise ValueError(f"No data returned for {ticker} ({start} – {end})")
        # Flatten MultiIndex columns produced by yfinance ≥ 0.2
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw.index = pd.to_datetime(raw.index)
        raw.sort_index(inplace=True)
        _save_to_cache(ticker, raw)
        return raw.loc[start:end].copy()

    # Should not reach here, but guard anyway
    return cached.loc[start:end].copy()  # type: ignore[return-value]


def fetch_universe(
    tickers: List[str],
    start: str,
    end: str,
    force_download: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Fetch all tickers; return dict {ticker: OHLCV DataFrame}."""
    result: Dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        result[ticker] = fetch_ticker(ticker, start, end, force_download)
    return result


def get_close_prices(
    tickers: List[str],
    start: str,
    end: str,
    force_download: bool = False,
) -> pd.DataFrame:
    """Return wide DataFrame of adjusted close prices, indexed by date."""
    data = fetch_universe(tickers, start, end, force_download)
    close = pd.DataFrame(
        {ticker: df["Close"] for ticker, df in data.items()}
    )
    close.index = pd.to_datetime(close.index)
    close.sort_index(inplace=True)
    return close
