# MacroTone: ML + NLP for Factor Allocation

MacroTone reproduces a factor-allocation workflow that blends macro data, NLP features, and deterministic backtesting utilities. The project runs entirely with local commands; no cloud services are required.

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

Running `uv run make report` produces:

- `data/processed/tearsheet.png` – equity, drawdown, rolling Sharpe, weight heatmap, and turnover plots.
- `data/processed/report.html` – single-file summary with inline figures, config dump, ablation/sweep tables, and coverage stats.
- `data/processed/regime_boxplot.png` plus associated CSV summaries.

All generated files are git-ignored so the working tree stays clean after local experimentation.
