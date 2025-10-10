from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend for CLI usage
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def generate_sample_data() -> None:
    np.random.seed(42)

    raw_dir = Path("data/raw")
    interim_dir = Path("data/interim")
    processed_dir = Path("data/processed")

    for path in [raw_dir / "ff", raw_dir / "fomc", interim_dir, processed_dir]:
        path.mkdir(parents=True, exist_ok=True)

    dates = pd.date_range("2020-01-31", periods=12, freq="ME")

    # Raw Fama-French factors
    ff = pd.DataFrame(
        {
            "HML": np.random.normal(0.01, 0.02, len(dates)),
            "SMB": np.random.normal(0.005, 0.015, len(dates)),
            "UMD": np.random.normal(0.004, 0.015, len(dates)),
            "Mkt_RF": np.random.normal(0.012, 0.02, len(dates)),
            "RF": np.full(len(dates), 0.001),
        },
        index=dates,
    )
    ff.to_parquet(raw_dir / "ff" / "ff_monthly.parquet")

    # Raw FRED sample data
    fred = pd.DataFrame(
        {
            "CPI": np.linspace(260, 270, len(dates)),
            "UNRATE": np.linspace(4.0, 4.5, len(dates)),
            "DGS10": np.linspace(1.5, 2.0, len(dates)),
            "DGS1": np.linspace(0.8, 1.2, len(dates)),
        },
        index=dates,
    )
    fred.to_parquet(raw_dir / "fred_monthly.parquet")

    # Interim NLP doc cache
    doc_scores = pd.DataFrame(
        {
            "path": [f"doc_{i}.txt" for i in range(len(dates))],
            "doc_month": dates,
            "n_chunks": np.random.randint(1, 3, len(dates)),
            "token_limit_hit": np.random.choice([True, False], len(dates)),
        }
    )
    doc_scores.to_parquet(interim_dir / "nlp_doc_scores.parquet", index=False)

    regime_scores = pd.DataFrame(
        {
            "pos_minus_neg": np.random.normal(0, 0.5, len(dates)),
            "pos_minus_neg_filled": np.random.normal(0, 0.5, len(dates)),
            "cov_docs": np.random.randint(1, 5, len(dates)),
        },
        index=dates,
    )
    regime_scores.to_parquet(interim_dir / "nlp_regime_scores.parquet")

    # Processed panel
    panel = fred.copy()
    panel["TERM_SPREAD"] = panel["DGS10"] - panel["DGS1"]
    panel = panel.join(ff[["HML", "SMB", "UMD", "Mkt_RF", "RF"]])
    panel.to_parquet(processed_dir / "panel.parquet")

    # Predictions
    preds = pd.DataFrame(
        {
            "HML": np.random.normal(0.01, 0.01, len(dates)),
            "SMB": np.random.normal(0.005, 0.008, len(dates)),
            "UMD": np.random.normal(0.004, 0.008, len(dates)),
            "Mkt_RF": ff["Mkt_RF"],
            "RF": ff["RF"],
        },
        index=dates,
    )
    preds.to_parquet(processed_dir / "preds.parquet")

    # Backtest sample
    weights = pd.DataFrame(
        {
            "w_HML": np.linspace(0.4, 0.2, len(dates)),
            "w_SMB": np.linspace(0.3, 0.4, len(dates)),
            "w_UMD": np.linspace(0.3, 0.4, len(dates)),
        },
        index=dates,
    )
    scores = weights.rename(columns=lambda c: c.replace("w_", "s_"))
    net = np.random.normal(0.01, 0.015, len(dates))
    gross = net + np.random.uniform(0.0002, 0.0005, len(dates))
    slippage = gross - net
    backtest = pd.DataFrame(
        {
            "net_ret": net,
            "gross_ret": gross,
            "slippage": slippage,
            "rf": ff["RF"],
            "turnover": np.random.uniform(0.05, 0.2, len(dates)),
        },
        index=dates,
    ).join(weights).join(scores)
    backtest.to_parquet(processed_dir / "backtest.parquet")

    # Rolling turnover
    backtest["turnover"].rolling(window=3, min_periods=1).mean().to_frame(
        name="turnover_rolling"
    ).to_parquet(processed_dir / "turnover_rolling.parquet")

    # Summaries
    ablation = pd.DataFrame(
        {
            "factor": ["HML", "SMB", "UMD"],
            "delta_sharpe": [-0.15, -0.08, -0.05],
            "delta_ic": [-0.04, -0.03, -0.02],
        }
    )
    ablation.to_csv(processed_dir / "ablation_summary.csv", index=False)

    sweep = pd.DataFrame(
        {
            "ridge_alpha": [0.5, 1.0, 3.0],
            "temperature": [0.3, 0.5, 0.7],
            "sharpe": [1.20, 1.35, 1.42],
            "ann_ret": [0.12, 0.14, 0.15],
            "ann_vol": [0.10, 0.11, 0.11],
            "max_dd": [-0.08, -0.07, -0.06],
            "is_best": [False, False, True],
        }
    )
    sweep.to_csv(processed_dir / "sweep_summary.csv", index=False)

    regime_summary = pd.DataFrame(
        {
            "regime": ["Neutral", "Risk-Off", "Risk-On"],
            "avg_port_ret": [0.01, -0.005, 0.018],
            "avg_excess_ret": [0.008, -0.007, 0.016],
            "vol_excess": [0.012, 0.009, 0.015],
            "n_obs": [5, 3, 4],
            "avg_nlp_cov_docs": [3.0, 2.0, 3.5],
        }
    ).set_index("regime")
    regime_summary.to_csv(processed_dir / "regime_summary.csv")

    coverage = pd.DataFrame(
        {
            "doc_month": dates,
            "docs": np.random.randint(1, 4, len(dates)),
            "avg_chunks": np.random.uniform(1.0, 1.8, len(dates)),
            "token_limit_hits": np.random.randint(0, 2, len(dates)),
        }
    )
    coverage["token_hit_pct"] = coverage["token_limit_hits"] / coverage["docs"].replace(
        0, np.nan
    )
    coverage.to_csv(processed_dir / "regime_coverage.csv", index=False)

    plt.figure(figsize=(6, 4))
    data = [
        np.random.normal(-0.002, 0.01, 10),
        np.random.normal(0.0, 0.01, 10),
        np.random.normal(0.01, 0.01, 10),
    ]
    plt.boxplot(data, tick_labels=["Risk-Off", "Neutral", "Risk-On"])
    plt.title("Strategy Monthly Returns by NLP Regime")
    plt.ylabel("Monthly Return")
    plt.tight_layout()
    plt.savefig(processed_dir / "regime_boxplot.png", dpi=120)
    plt.close()

    print("Sample data written to data/raw, data/interim, and data/processed")


def main() -> None:
    generate_sample_data()


if __name__ == "__main__":
    main()
