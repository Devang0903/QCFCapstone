from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from xgboost import XGBRegressor

from macrotones.models.baselines import fit_predict_ridge
from macrotones.utils.seed import DEFAULT_SEED, set_global_seed

CFG = yaml.safe_load(open("config/project.yaml"))
PRO = Path(CFG["data"]["out_processed"])

TARGETS = ["HML", "SMB", "UMD"]


def expanding_splits(n, min_train=120, test_size=1):
    # yields (train_idx, test_idx) month by month after warmup
    for test_end in range(min_train, n - test_size + 1):
        train_idx = np.arange(0, test_end)
        test_idx = np.arange(test_end, test_end + test_size)
        yield train_idx, test_idx


def main():
    set_global_seed(DEFAULT_SEED)
    panel = pd.read_parquet(PRO / "panel.parquet")
    X = panel.drop(columns=TARGETS + ["Mkt_RF", "RF"])
    Y = panel[TARGETS]
    idx = X.index

    preds = pd.DataFrame(index=idx, columns=TARGETS, dtype=float)

    for ttrain, ttest in expanding_splits(len(X), CFG["model"]["min_train_months"], 1):
        Xtr, Xte = X.iloc[ttrain], X.iloc[ttest]
        # Drop columns that are entirely NaN in the training slice
        non_all_nan_cols = Xtr.columns[Xtr.notna().any(axis=0)]
        Xtr = Xtr[non_all_nan_cols]
        Xte = Xte[non_all_nan_cols]
        for ycol in TARGETS:
            ytr = Y[ycol].iloc[ttrain]
            # ridge
            ridge_pred = fit_predict_ridge(Xtr, ytr, Xte)

            # xgb
            model = XGBRegressor(
                n_estimators=200,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
            )
            model.fit(Xtr, ytr)
            xgb_pred = float(model.predict(Xte)[0])

            # ensemble average
            preds.loc[idx[ttest[0]], ycol] = 0.5 * ridge_pred + 0.5 * xgb_pred

    out = pd.concat([preds, panel[["Mkt_RF", "RF"]]], axis=1).dropna()
    out_path = PRO / "preds.parquet"
    out.to_parquet(out_path)
    print(f"Saved predictions: {out.shape} -> {out_path}")


if __name__ == "__main__":
    main()
