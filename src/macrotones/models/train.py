import yaml, pandas as pd, numpy as np
from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

CFG = yaml.safe_load(open("config/project.yaml"))
PRO = Path(CFG["data"]["out_processed"])

TARGETS = ["HML","SMB","UMD"]

def expanding_splits(n, min_train=120, test_size=1):
    # yields (train_idx, test_idx) month by month after warmup
    for test_end in range(min_train, n - test_size + 1):
        train_idx = np.arange(0, test_end)
        test_idx  = np.arange(test_end, test_end + test_size)
        yield train_idx, test_idx

def main():
    panel = pd.read_parquet(PRO/"panel.parquet")
    X = panel.drop(columns=TARGETS + ["Mkt_RF","RF"])
    Y = panel[TARGETS]
    idx = X.index

    preds = pd.DataFrame(index=idx, columns=TARGETS, dtype=float)

    for ttrain, ttest in expanding_splits(len(X), CFG["model"]["min_train_months"], 1):
        Xtr, Xte = X.iloc[ttrain], X.iloc[ttest]
        for ycol in TARGETS:
            ytr = Y[ycol].iloc[ttrain]
            model = XGBRegressor(
                n_estimators=200, max_depth=3, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, random_state=42
            )
            model.fit(Xtr, ytr)
            preds.loc[idx[ttest[0]], ycol] = float(model.predict(Xte)[0])

    out = pd.concat([preds, panel[["Mkt_RF","RF"]]], axis=1).dropna()
    out_path = PRO / "preds.parquet"
    out.to_parquet(out_path)
    print(f"Saved predictions: {out.shape} -> {out_path}")

if __name__ == "__main__":
    main()
