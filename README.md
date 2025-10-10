# MacroTone: ML + NLP for Factor Allocation

MacroTone reproduces a factor-allocation workflow that blends macro data, NLP features, and deterministic backtesting utilities. The project runs entirely with local commands; no cloud services are required.

## Project Summary

**Factor Timing Strategy Using Macroeconomic Regimes and NLP**  
Contributors: Vidit Pokharna, Devang Ajmera, Osho Sharma

### Motivation
Factor investing (value, momentum, size) is often deployed statically, yet empirical work shows returns are regime-dependent. MacroTone pairs classic factor signals with NLP-derived macroeconomic regimes (FOMC minutes, macro releases) so the allocator can rotate exposures dynamically, improving risk-adjusted performance and drawdown control.

### Research Questions
- Can NLP on FOMC minutes and macro reports classify market regimes (expansion, slowdown, recession)?
- Do factor returns (value, momentum, size) vary systematically across these regimes?
- Does an ML-driven timing strategy improve Sharpe ratios and drawdown control relative to static allocations?

### Data Sources
- **WRDS**: CRSP stock returns, Compustat fundamentals, Fama-French factor libraries (via WRDS/Ken French).
- **Public**: FOMC minutes (federalreserve.gov), FRED macro time series (GDP, CPI, economic releases).
- **Optional**: Social sentiment feeds (e.g., X API) for macro commentary.

### Methodology
1. **NLP Regime Classification** – Apply FinBERT (or comparable transformer) to FOMC minutes/macro reports; label regimes as expansion vs. slowdown/recession.
2. **Feature Engineering** – Combine factor returns, macro indicators, and NLP regime scores.
3. **Modeling** – Use gradient boosting / random forests to predict next-period factor performance.
4. **Allocation** – Overweight factors with the highest predicted returns while respecting turnover and cost constraints.
5. **Backtesting** – Weekly rebalancing with realistic friction, benchmarked against buy-and-hold SPY and equal-weight factor allocations.

### Commands & Validation
- `PYTHONPATH=src uv run make run_all` – One-line command that lint-checks, formats, runs tests, executes the full pipeline (NLP, features, training, backtests, diagnostics), and launches the Streamlit UI with the latest artifacts.
- `uv run ruff check src ui` – Lint passed (no issues).
- `uv run pytest -q` – All tests passed (NumPy emits a benign divide warning in deterministic seed tests).
- `uv run make report` – Regenerates `data/processed/tearsheet.png` and `data/processed/report.html` used by the UI’s full-width tearsheet section.

## Quick Start (Local Only)

### One-button local run
```bash
# cached NLP -> full pipeline -> reports/diagnostics -> opens UI
PYTHONPATH=src uv run make run_all

# headless (no UI), fastest path, still refreshes artifacts
FAST=1 HEADLESS=1 PYTHONPATH=src uv run make quickstart

# include full FOMC crawl (slow, polite), then run all
RUN_NLP=full PYTHONPATH=src uv run make quickstart
```

The optional `uv run make all` target still executes the full pipeline end to end, but the sequence above keeps the workflow fast for day-to-day iteration.

> ℹ️ Legacy exploratory notebooks and ad-hoc scripts have intentionally been removed from the repository. All supported entry points are exposed either through the Makefile or the Python CLI described below.

## Quality Gates (Local)

- Format: `uv run make fmt`
- Lint: `uv run make lint`
- Type check: `uv run make type`
- Tests: `uv run make test`
- Combined check: `uv run make ci`
- Audit local datasets: `uv run make audit`

## Configuration & CLI

- Project settings live in [`config/project.yaml`](config/project.yaml). Key sections:
  - `project`: date range, rebalance cadence, and benchmark column.
  - `data`: paths for raw, interim, and processed outputs.
  - `model`: horizon, walk-forward settings, and Ridge/softmax hyperparameter grids.
  - `portfolio`: allocator choice, trade threshold, leverage/cash controls.
  - `costs`: slippage model (`fixed`, `vol`, or `spread`) and parameters.

- The local CLI mirrors the Makefile targets and allows one-off execution with arbitrary configs:

  ```bash
  uv run python -m macrotones.cli backtest --config config/project.yaml
  uv run python -m macrotones.cli report   --config config/project.yaml
  ```

  Every CLI invocation validates the config with Pydantic and prints the effective block before dispatching to the underlying module.

## NLP Regime Coverage

- `uv run make nlp` runs the FinBERT scorer against the existing FOMC cache.
- `uv run make nlp_full` fetches and scores the entire FOMC archive (long-running, performed once).
- Monthly NLP coverage, token-limit hit rates, and regime summaries are persisted to `data/processed/regime_coverage.csv` and `data/processed/regime_summary.csv`.
- The regime report (`uv run python -m macrotones.backtest.report_regime`) degrades gracefully when coverage is sparse and emits a coverage table alongside the box plot.

## Generated Artifacts

Running the end-to-end command (`PYTHONPATH=src uv run make run_all`) produces:

- `data/processed/tearsheet.png` – full tearsheet image (equity, drawdown, rolling Sharpe, weights, turnover) surfaced in the UI via the large “Tearsheet” section.
- `data/processed/report.html` – standalone HTML report with inline figures, config snapshot, ablations, sweeps, and regime diagnostics (linked directly from the UI).
- `data/processed/regime_summary.csv` / `regime_coverage.csv` – latest NLP regime outputs (mtime-busted loader ensures the UI always reads fresh files).
- `data/processed/equity_curve.png`, `rolling_sharpe.png`, `ridge_coeffs.png`, `regime_boxplot.png` – supplementary charts referenced by the Streamlit application.

All generated files are git-ignored so the working tree stays clean after local experimentation.
