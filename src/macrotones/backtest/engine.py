from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from macrotones.portfolio.allocators import build_weights
from macrotones.utils.seed import DEFAULT_SEED, set_global_seed

from . import __package__  # noqa


def ann_ret(x):
    return (1 + x).prod() ** (12 / len(x)) - 1


def ann_vol(x):
    return x.std() * np.sqrt(12)


def sharpe_excess(x, rf):
    excess = x - rf
    if excess.std() == 0 or np.isnan(excess.std()):
        return np.nan
    return (excess.mean() / excess.std()) * np.sqrt(12)


def main():
    set_global_seed(DEFAULT_SEED)
    cfg = yaml.safe_load(open("config/project.yaml"))
    pro = Path(cfg["data"]["out_processed"])
    raw = Path(cfg["data"]["out_raw"])

    preds = pd.read_parquet(pro / "preds.parquet")  # index: datetime (month-end)
    ff = pd.read_parquet(
        raw / "ff" / "ff_monthly.parquet"
    )  # has Mkt_RF, SMB, HML, UMD, RF

    # Align monthly index
    preds.index = pd.to_datetime(preds.index)
    ff.index = pd.to_datetime(ff.index)

    # Factor columns to trade & realized returns
    factors = [
        c
        for c in ["Mkt_RF", "SMB", "HML", "UMD"]
        if c in preds.columns and c in ff.columns
    ]
    if not factors:
        raise ValueError("No overlapping factor columns found in preds vs ff.")

    # Slice period with both preds & realized
    idx = preds.index.intersection(ff.index)
    preds = preds.reindex(idx).sort_index()
    ff = ff.reindex(idx).sort_index()

    rows = []
    prev_w = None
    cfg_port = cfg.get("portfolio", {})

    for t in idx:
        # trailing history up to t-1 (for vol/cov and risk targeting)
        hist_slice = ff.loc[:t].dropna()
        if len(hist_slice) > 0:
            hist_slice = hist_slice[factors]

        mu = preds.loc[t, factors]  # predicted next-month returns per factor
        w, turnover, score = build_weights(mu, hist_slice, cfg_port, prev_w=prev_w)

        # realized monthly returns
        r = ff.loc[t, factors]
        rf = float(ff.loc[t, "RF"]) if "RF" in ff.columns else 0.0

        # portfolio gross return: cash (rf) + factor legs
        port_gross = rf + float((w * r).sum())

        # trading costs from turnover
        cost_bps = float(cfg_port.get("cost_bps", 0.0))
        cost = turnover * (cost_bps * 1e-4)

        port_net = port_gross - cost

        rows.append(
            {
                "date": t,
                "rf": rf,
                "port_ret_gross": port_gross,
                "port_ret": port_net,
                "turnover": turnover,
                "cost": cost,
                **{f"ret_{f}": float(r[f]) for f in factors},
                **{f"w_{f}": float(w.get(f, 0.0)) for f in factors},
                **{f"s_{f}": float(score.get(f, 0.0)) for f in factors},
            }
        )

        prev_w = w

    bt = pd.DataFrame(rows).set_index("date")
    out_path = pro / "backtest.parquet"
    bt.to_parquet(out_path)

    # Console summary
    ar = ann_ret(bt["port_ret"])
    av = ann_vol(bt["port_ret"])
    shr = sharpe_excess(bt["port_ret"], bt["rf"])
    mdd = (
        (bt["port_ret"] + 1).cumprod().div((bt["port_ret"] + 1).cumprod().cummax()) - 1
    ).min()

    print(f"  AnnRet: {ar:0.4f}")
    print(f"  AnnVol: {av:0.4f}")
    print(f"  Sharpe_excess: {shr:0.4f}")
    print(f"  MaxDD: {mdd:0.4f}")


if __name__ == "__main__":
    main()
