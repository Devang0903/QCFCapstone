import yaml
from pathlib import Path
import numpy as np
import pandas as pd

def _align(preds, ff, cols):
    idx = preds.index.intersection(ff.index)
    return preds.reindex(idx), ff.reindex(idx)

def main():
    cfg = yaml.safe_load(open("config/project.yaml"))
    pro = Path(cfg["data"]["out_processed"]); raw = Path(cfg["data"]["out_raw"])

    preds = pd.read_parquet(pro / "preds.parquet")
    ff = pd.read_parquet(raw / "ff" / "ff_monthly.parquet")

    preds.index = pd.to_datetime(preds.index); ff.index = pd.to_datetime(ff.index)
    cols = [c for c in ["Mkt_RF","SMB","HML","UMD"] if c in preds.columns and c in ff.columns]
    if not cols:
        print("No overlapping factor columns for diagnostics."); return

    preds, ff = _align(preds, ff, cols)

    # Full-sample IC/hit-rate
    summary = []
    for c in cols:
        x = preds[c].astype(float)
        y = ff[c].astype(float)
        pear = float(x.corr(y))
        spear = float(x.corr(y, method="spearman"))
        hit = float((np.sign(x) == np.sign(y)).mean())
        summary.append({"factor": c, "pearson_ic": pear, "spearman_ic": spear, "hit_rate": hit})

    df_sum = pd.DataFrame(summary).set_index("factor").sort_index()
    df_sum.to_csv(pro / "ic_summary.csv")

    # Rolling 36m Pearson IC
    roll = {}
    for c in cols:
        roll[c] = preds[c].rolling(36).corr(ff[c])
    pd.DataFrame(roll).to_parquet(pro / "ic_rolling.parquet")

    print("Saved IC diagnostics to:", pro)

if __name__ == "__main__":
    main()
