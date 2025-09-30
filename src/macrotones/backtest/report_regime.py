import yaml, pandas as pd, numpy as np
from pathlib import Path

CFG = yaml.safe_load(open("config/project.yaml"))
INT = Path(CFG["data"]["out_interim"])
PRO = Path(CFG["data"]["out_processed"])

def summarize(ret, rf):
    ann = 12*ret.mean()
    vol = np.sqrt(12)*ret.std(ddof=0)
    sharpe = np.sqrt(12)*((ret-rf).mean()/ (ret-rf).std(ddof=0))
    dd = ((1+ret).cumprod()/ (1+ret).cumprod().cummax()-1).min()
    return {"AnnRet": float(ann), "AnnVol": float(vol), "Sharpe_excess": float(sharpe), "MaxDD": float(dd)}

def main():
    bt = pd.read_parquet(PRO/"backtest.parquet")
    # use pos_minus_neg terciles as regimes (lagged in features)
    nlp = pd.read_parquet(INT/"nlp_regime_scores.parquet")
    nlp = nlp[["pos_minus_neg"]].dropna()
    # align and join
    J = bt.join(nlp, how="left")
    if J["pos_minus_neg"].notna().sum() < 36:
        print("Insufficient NLP regime data for slicing; skipping.")
        return
    q = J["pos_minus_neg"].quantile([0.33,0.66])
    low, high = q.iloc[0], q.iloc[1]
    J["regime"] = pd.cut(J["pos_minus_neg"], [-np.inf, low, high, np.inf], labels=["low","mid","high"])
    tbl = {}
    for rg in ["low","mid","high"]:
        sl = J[J["regime"]==rg]
        if len(sl)>12:
            tbl[rg] = summarize(sl["port_ret"], sl["rf"])
    out = pd.DataFrame(tbl).T
    out_path = PRO/"regime_summary.csv"
    out.to_csv(out_path)
    print("Saved regime summary ->", out_path)
    print(out)

if __name__ == "__main__":
    main()


