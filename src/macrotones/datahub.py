from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

from macrotones.api import loader

CACHE_DIR = Path(".cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=8)
def load_backtest(config_path: Path | None = None) -> pd.DataFrame:
    path = config_path or loader.DEFAULT_CONFIG
    return loader.load_backtest(path)


@lru_cache(maxsize=8)
def load_macro_panel(config_path: Path | None = None) -> pd.DataFrame:
    path = config_path or loader.DEFAULT_CONFIG
    return loader.load_macro_panel(path)


@lru_cache(maxsize=8)
def load_llm_log(config_path: Path | None = None) -> pd.DataFrame:
    path = config_path or loader.DEFAULT_CONFIG
    return loader.load_llm_policy_log(path)


def cache_frame(df: pd.DataFrame, name: str) -> Path:
    cache_path = CACHE_DIR / f"{name}.pkl"
    df.to_pickle(cache_path)
    return cache_path


def load_cached_frame(name: str) -> pd.DataFrame | None:
    cache_path = CACHE_DIR / f"{name}.pkl"
    if not cache_path.exists():
        return None
    return pd.read_pickle(cache_path)


def cache_regime_correlation(df: pd.DataFrame) -> Path:
    return cache_frame(df, "regime_corr")


def load_regime_correlation() -> pd.DataFrame | None:
    return load_cached_frame("regime_corr")


__all__ = [
    "cache_frame",
    "cache_regime_correlation",
    "load_backtest",
    "load_cached_frame",
    "load_llm_log",
    "load_macro_panel",
    "load_regime_correlation",
]
