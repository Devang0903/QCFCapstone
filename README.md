# MacroTone: ML + NLP for Factor Allocation

Quick start

```bash
PYTHONPATH=src uv run make all
```

Notes
- Data pipeline fetches FRED, Fama-French (FF3 + UMD), and FOMC minutes (HTML/PDF → text) with polite rate limits.
- NLP features are built with FinBERT tone and aggregated monthly.
- Features apply release lags per `config/project.yaml`; `TERM_SPREAD` recomputed after lagging.
- Models ensemble XGBoost with Ridge; portfolio supports `topk`, `softmax`, and `sharpe` allocators with turnover costs.
- Reports save `equity_curve.png` and `rolling_sharpe.png`; regime report may skip if insufficient NLP months.
- IC diagnostics are computed using predictions at month *t* versus realized factor returns at *t+1* (no look-ahead), and `Mkt_RF` is excluded from IC reporting.