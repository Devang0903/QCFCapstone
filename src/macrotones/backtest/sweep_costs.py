import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from macrotones.portfolio.allocators import build_weights


def ann_ret(x):
    return (1 + x).prod() ** (12 / len(x)) - 1


def ann_vol(x):
    return x.std() * np.sqrt(12)


def sharpe_excess(x, rf):
    excess = x - rf
    if excess.std() == 0 or np.isnan(excess.std()):
        return np.nan
    return (excess.mean() / excess.std()) * np.sqrt(12)


def max_dd(x):
    return ((1 + x).cumprod().div((1 + x).cumprod().cummax()) - 1).min()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--costs", type=str, default="0,5,10,15,25")
    args = parser.parse_args()

    cfg = yaml.safe_load(open("config/project.yaml"))
    pro = Path(cfg["data"]["out_processed"])
    raw = Path(cfg["data"]["out_raw"])

    preds = pd.read_parquet(pro / "preds.parquet")
    ff = pd.read_parquet(raw / "ff" / "ff_monthly.parquet")

    preds.index = pd.to_datetime(preds.index)
    ff.index = pd.to_datetime(ff.index)

    factors = [
        c
        for c in ["Mkt_RF", "SMB", "HML", "UMD"]
        if c in preds.columns and c in ff.columns
    ]
    if not factors:
        print("No overlapping factor columns found.")
        return

    # Parse costs
    cost_bps_list = [float(x.strip()) for x in args.costs.split(",")]

    results = []

    for cost_bps in cost_bps_list:
        # Update config for this cost level
        cfg_port = cfg.get("portfolio", {}).copy()
        cfg_port["cost_bps"] = cost_bps

        # Run backtest with this cost level
        port_rets = []
        prev_w = None

        for t in preds.index:
            # Get trailing history for vol estimation
            hist_slice = ff.loc[:t].dropna()
            if len(hist_slice) > 0:
                hist_slice = hist_slice[factors]

            # Get predictions and realized returns
            mu = preds.loc[t, factors]
            r = ff.loc[t, factors]
            rf = float(ff.loc[t, "RF"]) if "RF" in ff.columns else 0.0

            # Build weights using existing allocator logic
            w, turnover, score = build_weights(mu, hist_slice, cfg_port, prev_w=prev_w)

            # Portfolio return
            port_gross = rf + float((w * r).sum())

            # Trading costs
            cost = turnover * (cost_bps * 1e-4)
            port_net = port_gross - cost

            port_rets.append(port_net)
            prev_w = w

        # Compute metrics
        port_series = pd.Series(port_rets, index=preds.index)
        rf_series = (
            ff["RF"].reindex(preds.index)
            if "RF" in ff.columns
            else pd.Series(0.0, index=preds.index)
        )

        ar = ann_ret(port_series)
        av = ann_vol(port_series)
        shr = sharpe_excess(port_series, rf_series)
        dd = max_dd(port_series)

        results.append(
            {
                "cost_bps": cost_bps,
                "ann_ret": ar,
                "ann_vol": av,
                "sharpe_excess": shr,
                "max_dd": dd,
            }
        )

        print(
            f"Cost {cost_bps:2.0f} bps: Sharpe {shr:.3f}, Return {ar:.3f}, Vol {av:.3f}"
        )

    # Save results
    df_results = pd.DataFrame(results)
    out_path = pro / "costs_sweep.csv"
    df_results.to_csv(out_path, index=False)

    print(f"Saved cost sweep results to: {out_path}")


if __name__ == "__main__":
    main()
