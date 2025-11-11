from __future__ import annotations

import pandas as pd


def smooth_lambda(series: pd.Series, span: int = 6) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def inverse_variance(series: pd.Series, window: int = 6) -> pd.Series:
    var = series.rolling(window, min_periods=2).var().bfill()
    inv = 1.0 / (var + 1e-4)
    return inv / inv.max()


__all__ = ["inverse_variance", "smooth_lambda"]
