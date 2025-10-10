"""Deterministic seeding utilities for MacroTone."""

from __future__ import annotations

import os
import random
from typing import Final

import numpy as np

try:  # pragma: no cover - optional dependency
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]

try:  # pragma: no cover - optional dependency
    from xgboost import random as xgb_random
except Exception:  # pragma: no cover
    xgb_random = None  # type: ignore[assignment]

DEFAULT_SEED: Final[int] = 42


def set_global_seed(seed: int = DEFAULT_SEED) -> int:
    """Seed Python, NumPy, Torch, and XGBoost helpers deterministically."""

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():  # pragma: no cover - GPU optional
            torch.cuda.manual_seed_all(seed)

    if xgb_random is not None:
        try:
            xgb_random.set_seed(seed)
        except Exception:  # pragma: no cover - safeguard against API drift
            pass

    return seed


__all__ = ["set_global_seed", "DEFAULT_SEED"]
