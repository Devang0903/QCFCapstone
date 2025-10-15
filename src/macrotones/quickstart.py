"""
MacroTone quickstart orchestrator for local runs.

Steps:
- Optional: full NLP crawl+score (or reuse cache)
- Core pipeline: features -> train -> backtest -> report -> diagnostics
- Optional: extras: walkforward, cost sweep
- Launch UI (unless HEADLESS=1)
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

DATA_THRESHOLD_MONTHS = 60

ROOT = Path(__file__).resolve().parents[2]


def _run(cmd: list[str]) -> None:
    print(">>", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=ROOT)


def main() -> None:
    data_path = ROOT / "data" / "raw" / "ff" / "ff_monthly.parquet"
    needs_seed = True
    if data_path.exists():
        try:
            ff_preview = pd.read_parquet(data_path, columns=["Mkt_RF"])
            needs_seed = len(ff_preview) < DATA_THRESHOLD_MONTHS
        except Exception:
            needs_seed = True
    marker = ROOT / "data" / ".sample_seed"
    if needs_seed:
        print("Seeding sample data for quickstart...")
        _run([sys.executable, "-m", "macrotones.tools.sample_data"])
    skip_cached_nlp = marker.exists()

    # 0) Quality gates (fast) to catch obvious issues early
    _run([sys.executable, "-m", "ruff", "check", "src", "tests"])
    _run([sys.executable, "-m", "black", "--check", "src", "tests"])
    _run([sys.executable, "-m", "pytest", "-q"])

    # 1) NLP (fast path by default; set RUN_NLP=full for full crawl)
    if skip_cached_nlp:
        os.environ["MACROTONES_SKIP_NLP"] = "1"
    else:
        os.environ.pop("MACROTONES_SKIP_NLP", None)
    if os.environ.get("RUN_NLP", "cache") == "full":
        _run([sys.executable, "-m", "macrotones.data.fetch_fomc"])
    _run([sys.executable, "-m", "macrotones.nlp.finbert_scoring"])

    # 2) Core pipeline
    _run([sys.executable, "-m", "macrotones.features.dataset"])
    _run([sys.executable, "-m", "macrotones.models.train"])
    _run([sys.executable, "-m", "macrotones.backtest.engine"])
    _run([sys.executable, "-m", "macrotones.backtest.reports"])
    _run([sys.executable, "-m", "macrotones.backtest.report_regime"])
    _run([sys.executable, "-m", "macrotones.backtest.diagnostics"])

    # 3) Optional research sweeps (skip if FAST=1)
    if os.environ.get("FAST", "0") != "1":
        _run(
            [
                sys.executable,
                "-m",
                "macrotones.backtest.walkforward",
                "--train_years",
                "10",
                "--test_years",
                "3",
                "--step_years",
                "3",
            ]
        )
        _run(
            [
                sys.executable,
                "-m",
                "macrotones.backtest.sweep_costs",
                "--costs",
                "0,5,10,25",
            ]
        )

    # 4) Launch UI unless headless
    if os.environ.get("HEADLESS", "0") != "1":
        # Pass through to Streamlit with the freshest artifacts
        _run([sys.executable, "-m", "streamlit", "run", "ui/app.py"])


if __name__ == "__main__":
    main()
