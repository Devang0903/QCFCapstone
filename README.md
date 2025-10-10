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

## Quick Start (one command)

```bash
# End-to-end: lint/type/test → full factor/NLP pipeline → reports/diagnostics → launch UI
PYTHONPATH=src uv run make quickstart
```

The quickstart orchestrator (`src/macrotones/quickstart.py`) supports toggles:

* `FAST=1` (skips slow sweeps; uses smaller windows)
* `RUN_NLP=0/1` (skip/enable FOMC crawl + FinBERT scoring)
* `HEADLESS=1` (don’t launch UI)

Examples:

```bash
FAST=1 RUN_NLP=0 HEADLESS=1 PYTHONPATH=src uv run make quickstart
```

---

## Dashboard (Streamlit)

* Run locally:

```bash
PYTHONPATH=src uv run make ui
# or
uv run streamlit run ui/app.py
```

* Theme: **dark** by default via `.streamlit/config.toml`.
* All text/axes/legends are high-contrast; Plotly renders through a single helper with `config=` only (no deprecated kwargs).
* **Tearsheet** now renders **full width** on the Overview tab, with a button to open the full HTML report.

Artifacts the UI reads from `data/processed/`:

* `tearsheet.png`, `report.html`
* `backtest.parquet`, `ic_summary.csv`, `ic_rolling.parquet`
* `regime_summary.csv`, `regime_coverage.csv`

If the UI looks stale, re-run:

```bash
PYTHONPATH=src uv run make report
```

---

## Reports & Artifacts

Generate/refresh reports:

```bash
PYTHONPATH=src uv run make report
```

Outputs:

* `data/processed/tearsheet.png` (equity, drawdown, rolling Sharpe with min-window fallback, weights heatmap, turnover)
* `data/processed/report.html` (single-file summary)
* `data/processed/equity_curve.png`, `rolling_sharpe.png`
* `data/processed/backtest.parquet`, `preds.parquet`

---

## NLP Regime Coverage

Full crawl + scoring (may be slow/polite):

```bash
PYTHONPATH=src uv run make nlp_full
# or run separately:
PYTHONPATH=src uv run make fetch_fomc
PYTHONPATH=src uv run make nlp
```

* Crawler saves normalized FOMC text under `data/raw/fomc/` (idempotent, hashed).
* FinBERT scoring writes `data/interim/nlp_doc_scores.parquet` (doc cache) and
  `data/interim/nlp_regime_scores.parquet`.
* Feature builder prefers **_filled** NLP columns; regime report always produces:

  * `data/processed/regime_summary.csv`
  * `data/processed/regime_coverage.csv`
  * `data/processed/regime_boxplot.png`

---

## Quality Gates (local only)

```bash
# Lint/format
uv run ruff check src ui
uv run black --check .

# Types
uv run mypy src

# Tests
uv run pytest -q
```

Enable pre-commit hooks (optional):

```bash
uv run pre-commit install
```

---

## Determinism / Seeds

We set a global seed across Python/NumPy/sklearn/xgboost/(torch if present).
Utility: `src/macrotones/utils/seed.py`. Entry points call it automatically.

---

## CLI (validated config)

```bash
# Validate config and run steps
uv run python -m macrotones.cli features --config config/project.yaml
uv run python -m macrotones.cli backtest --config config/project.yaml
uv run python -m macrotones.cli report --config config/project.yaml

# Other subcommands: crawl, score, diag, walkforward, costs
```

Config schema is enforced via Pydantic (`src/macrotones/config/schema.py`).

---

## Makefile Targets

```bash
make all           # data + nlp + features + train + backtest + report
make nlp_full      # crawler + scorer
make features
make train
make backtest
make report
make diag          # IC diagnostics
make walkforward   # rolling OOS windows
make costs         # cost/slippage sweep
make sample_data   # small fixtures for local dev
make audit         # data manifest check
make quickstart    # one-button orchestrator
```

---

## Data Audit (manifest)

Integrity check for key files (SHA1/size/rows):

```bash
uv run python -m macrotones.tools.audit_data
# Update manifest after intentional changes:
uv run python -m macrotones.tools.audit_data --update
```

Writes/compares `data/manifest.json` for:

* `data/raw/ff/ff_monthly.parquet`
* `data/raw/fomc/*.txt` (aggregated)
* `data/interim/nlp_doc_scores.parquet`
* `data/processed/*`

---

## Troubleshooting

* **Plotly deprecation warnings**: All figures must render via `show_plotly(fig)` which calls `st.plotly_chart(fig, config=PLOTLY_CONFIG)` (no deprecated kwargs).
* **Rolling Sharpe empty early**: We use a **min window of 3** observations; expect the panel to populate after month 3.
* **UI not updating NLP**: Re-run `make nlp_full` followed by `make report` (mtime-based cache busting is enabled).
* **Too slow**: Use `FAST=1` with `make quickstart` to skip sweeps and shrink windows.

---

## Intentional Removals

Legacy notebooks and scripts were removed/are unnecessary:

* `*.ipynb`, `build_panel.py`, `fetch_compustat.py`, `fetch_crsp.py`,
  `factor_exposures.py`, `predict.py`, `regime_label.py`, `costs.py`, `rebalance.py`

The current pipeline replaces them with modular, tested components.
