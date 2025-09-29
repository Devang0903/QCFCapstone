import yaml, pandas as pd, numpy as np
from pathlib import Path
from macrotones.portfolio.allocators import sharpe_weights
from macrotones.backtest.metrics import summary

CFG = yaml.safe_load(open("config/project.yaml"))
PRO = Path(CFG["data"]["out_processed"])
COST_BPS = CFG["costs"]["bps_per_turnover"]

TARGETS = ["HML","SMB","UMD"]

def main():
    panel = pd.read_parquet(PRO/"panel.parquet") # realized future (shifted) in columns
    preds = pd.read_parquet(PRO/"preds.parquet") # predictions at t for t+1
    
    # align indexes
    common_idx = preds.index.intersection(panel.index)
    preds = preds.loc[common_idx, TARGETS]
    ff    = panel.loc[common_idx, TARGETS + ["Mkt_RF","RF"]]

    weights_hist = []
    port_rets = []

    # rolling realized series for vol estimate
    realized_hist = []

    prev_w = pd.Series(0.0, index=TARGETS)

    for dt in common_idx:
        # realized hist up to t for vols
        hist_df = pd.DataFrame(realized_hist, columns=TARGETS, index=common_idx[:len(realized_hist)]) if realized_hist else pd.DataFrame(columns=TARGETS)
        w = sharpe_weights(
            preds.loc[dt],
            hist_df,
            long_only=CFG["portfolio"]["long_only"],
            k_top=2,
            epsilon=0.05,
            prev_w=prev_w
        )

        # turnover cost
        turnover = (w - prev_w).abs().sum()
        cost = (COST_BPS/10000.0) * turnover

        # next-month realized factor returns (remember: in panel, TARGETS are y(t+1))
        r = ff.loc[dt, TARGETS].dot(w) - cost
        port_rets.append(r)
        weights_hist.append(w)
        prev_w = w

        # append realized factor vector for future vol calc
        realized_hist.append(ff.loc[dt, TARGETS].values)

    port = pd.Series(port_rets, index=common_idx, name="port_ret")
    rf   = ff["RF"].reindex(common_idx)
    summ = summary(port, rf)
    res = pd.DataFrame({
        "port_ret": port,
        "rf": rf,
        "Mkt_RF": ff["Mkt_RF"].reindex(common_idx)
    })

    out_path = PRO / "backtest.parquet"
    res.to_parquet(out_path)
    for k,v in summ.items():
        print(f"  {k}: {v:.4f}")

if __name__ == "__main__":
    main()
