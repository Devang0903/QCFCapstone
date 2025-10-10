# MacroTone: ML + NLP for Factor Allocation

Quick start

```bash
PYTHONPATH=src uv run make all
```

## Quality gates

- Format: `uv run make fmt`
- Lint: `uv run make lint`
- Types: `uv run make type`
- Tests: `uv run make test`
- Combined CI check: `uv run make ci`

Notes
- Data pipeline fetches FRED, Fama-French (FF3 + UMD), and FOMC minutes (HTML/PDF → text) with polite rate limits.
- NLP features are built with FinBERT tone and aggregated monthly.
- Features apply release lags per `config/project.yaml`; `TERM_SPREAD` recomputed after lagging.
- Models ensemble XGBoost with Ridge; portfolio supports `topk`, `softmax`, and `sharpe` allocators with turnover costs.
- Reports save `equity_curve.png` and `rolling_sharpe.png`; the regime report now auto-generates quantile regimes even with sparse NLP coverage.
- IC diagnostics are computed using predictions at month *t* versus realized factor returns at *t+1* (no look-ahead), and `Mkt_RF` is excluded from IC reporting.

## NLP Regime Coverage

- Run `make nlp_full` to crawl & score the full FOMC archive (slow during the first build).
- Filled NLP tone features apply a 3-month half-life exponential decay to bridge sparse months.
- The regime report degrades gracefully with partial coverage and assigns regimes using quantiles.
