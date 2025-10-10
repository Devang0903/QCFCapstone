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

ROOT = Path(__file__).resolve().parents[2]


def _run(cmd: list[str]) -> None:
    print(">>", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=ROOT)


def main() -> None:
    # 0) Quality gates (fast) to catch obvious issues early
    _run([sys.executable, "-m", "ruff", "check", "src", "tests"])
    _run([sys.executable, "-m", "black", "--check", "src", "tests"])
    _run([sys.executable, "-m", "pytest", "-q"])

    # 1) NLP (fast path by default; set RUN_NLP=full for full crawl)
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
