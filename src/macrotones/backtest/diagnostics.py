from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from macrotones.utils.seed import DEFAULT_SEED, set_global_seed


def main() -> None:
    set_global_seed(DEFAULT_SEED)
    cfg: dict[str, Any] = yaml.safe_load(open("config/project.yaml"))
    pro = Path(cfg["data"]["out_processed"])
    raw = Path(cfg["data"]["out_raw"])

    preds = pd.read_parquet(pro / "preds.parquet")
    ff = pd.read_parquet(raw / "ff" / "ff_monthly.parquet")

    preds.index = pd.to_datetime(preds.index)
    ff.index = pd.to_datetime(ff.index)

    FACTORS = [
        c
        for c in ["HML", "SMB", "UMD", "Mkt_RF"]
        if c in preds.columns and c in ff.columns
    ]
    # Exclude Mkt_RF from reported ICs by default:
    REPORT_FACTORS = [f for f in FACTORS if f != "Mkt_RF"]

    if not REPORT_FACTORS:
        print("No overlapping factor columns for diagnostics.")
        return

    # Create realized next-month series (t -> t+1 alignment)
    real_next = ff[FACTORS].shift(-1)
    real_next = real_next.reindex(preds.index)

    # Full-sample IC/hit-rate
    summary = []
    for f in REPORT_FACTORS:
        x = preds[f].astype(float)
        y = real_next[f].astype(float).reindex_like(x)

        # Drop rows where either is NaN
        mask = x.notna() & y.notna()
        x_clean = x[mask]
        y_clean = y[mask]

        if len(x_clean) < 2:
            pear = spear = hit = np.nan
        else:
            pear = float(x_clean.corr(y_clean, method="pearson"))
            spear = float(x_clean.corr(y_clean, method="spearman"))
            hit = float((x_clean.mul(y_clean).gt(0)).mean())

        summary.append(
            {"factor": f, "pearson_ic": pear, "spearman_ic": spear, "hit_rate": hit}
        )

    df_sum = pd.DataFrame(summary).set_index("factor").sort_index()
    df_sum.to_csv(pro / "ic_summary.csv")

    # Rolling 36m Pearson IC
    roll = {}
    for f in REPORT_FACTORS:
        x = preds[f].astype(float)
        y = real_next[f].astype(float).reindex_like(x)
        roll[f] = x.rolling(36).corr(y)

    pd.DataFrame(roll).to_parquet(pro / "ic_rolling.parquet")

    print("Saved IC diagnostics to:", pro)


if __name__ == "__main__":
    main()
