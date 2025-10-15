from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from macrotones.portfolio.allocators import build_weights
from macrotones.utils.seed import DEFAULT_SEED, set_global_seed


def ann_ret(x: pd.Series) -> float:
    return float((1 + x).prod() ** (12 / len(x)) - 1)


def ann_vol(x: pd.Series) -> float:
    return float(x.std() * np.sqrt(12))


def sharpe_excess(x: pd.Series, rf: pd.Series) -> float:
    excess = x - rf
    if excess.std() == 0 or np.isnan(excess.std()):
        return np.nan
    return float((excess.mean() / excess.std()) * np.sqrt(12))


def max_dd(x: pd.Series) -> float:
    return float(((1 + x).cumprod().div((1 + x).cumprod().cummax()) - 1).min())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_years", type=int, default=10)
    parser.add_argument("--test_years", type=int, default=3)
    parser.add_argument("--step_years", type=int, default=3)
    parser.add_argument("--start", type=str, default="2000-01-31")
    parser.add_argument("--end", type=str, default="2025-07-31")
    args = parser.parse_args()

    set_global_seed(DEFAULT_SEED)

    cfg: dict[str, Any] = yaml.safe_load(open("config/project.yaml"))
    pro = Path(cfg["data"]["out_processed"])
    raw = Path(cfg["data"]["out_raw"])

    preds = pd.read_parquet(pro / "preds.parquet")
    ff = pd.read_parquet(raw / "ff" / "ff_monthly.parquet")

    preds.index = pd.to_datetime(preds.index)
    ff.index = pd.to_datetime(ff.index)

    # Filter to date range
    start = pd.to_datetime(args.start)
    end = pd.to_datetime(args.end)
    preds = preds.loc[start:end]
    ff = ff.loc[start:end]

    factors = [
        c
        for c in ["Mkt_RF", "SMB", "HML", "UMD"]
        if c in preds.columns and c in ff.columns
    ]
    if not factors:
        print("No overlapping factor columns found.")
        return

    cfg_port = cfg.get("portfolio", {})
    results = []

    # Walk forward windows
    current = start
    while current < end:
        train_end = current + pd.DateOffset(years=args.train_years)
        test_start = train_end
        test_end = test_start + pd.DateOffset(years=args.test_years)

        if test_end > end:
            break

        # Filter to test period
        test_preds = preds.loc[test_start:test_end]
        test_ff = ff.loc[test_start:test_end]

        if len(test_preds) < 12:  # Need at least 1 year of data
            current += pd.DateOffset(years=args.step_years)
            continue

        # Compute portfolio returns for test period
        port_rets = []
        prev_w = None

        for t in test_preds.index:
            # Get trailing history for vol estimation
            hist_slice = ff.loc[:t].dropna()
            if len(hist_slice) > 0:
                hist_slice = hist_slice[factors]

            # Get predictions and realized returns
            mu = test_preds.loc[t, factors]
            r = test_ff.loc[t, factors]
            rf = float(test_ff.loc[t, "RF"]) if "RF" in test_ff.columns else 0.0

            # Build weights using existing allocator logic
            w, turnover, _score = build_weights(mu, hist_slice, cfg_port, prev_w=prev_w)

            # Portfolio return
            port_gross = rf + float((w * r).sum())

            # Trading costs
            cost_bps = float(cfg_port.get("cost_bps", 0.0))
            cost = turnover * (cost_bps * 1e-4)
            port_net = port_gross - cost

            port_rets.append(port_net)
            prev_w = w

        # Compute OOS metrics
        port_series = pd.Series(port_rets, index=test_preds.index)
        rf_series = (
            test_ff["RF"].reindex(test_preds.index)
            if "RF" in test_ff.columns
            else pd.Series(0.0, index=test_preds.index)
        )

        ar = ann_ret(port_series)
        av = ann_vol(port_series)
        shr = sharpe_excess(port_series, rf_series)
        dd = max_dd(port_series)

        results.append(
            {
                "train_start": current.strftime("%Y-%m-%d"),
                "train_end": train_end.strftime("%Y-%m-%d"),
                "test_start": test_start.strftime("%Y-%m-%d"),
                "test_end": test_end.strftime("%Y-%m-%d"),
                "oos_ann_ret": ar,
                "oos_ann_vol": av,
                "oos_sharpe": shr,
                "oos_max_dd": dd,
            }
        )

        current += pd.DateOffset(years=args.step_years)

    # Save results
    df_results = pd.DataFrame(results)
    out_path = pro / "walkforward_oos.csv"
    df_results.to_csv(out_path, index=False)

    # Print summary
    if len(df_results) > 0:
        print(f"Walk-forward analysis: {len(df_results)} windows")
        print(f"Average OOS Sharpe: {df_results['oos_sharpe'].mean():.3f}")
        print(f"Average OOS Return: {df_results['oos_ann_ret'].mean():.3f}")
        print(f"Average OOS Vol: {df_results['oos_ann_vol'].mean():.3f}")
        print(f"Average Max DD: {df_results['oos_max_dd'].mean():.3f}")
        print(f"Saved to: {out_path}")
    else:
        print("No valid windows found.")


if __name__ == "__main__":
    main()
