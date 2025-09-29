import numpy as np, pandas as pd

def sharpe_weights(pred_mu: pd.Series, hist_df: pd.DataFrame, long_only=True, k_top=2, epsilon=0.05, prev_w=None):
    # estimate vol from trailing 12m
    if hist_df is None or hist_df.empty:
        vol = pd.Series(np.nan, index=pred_mu.index)
    else:
        vol = hist_df.rolling(12).std().iloc[-1].reindex(pred_mu.index)
    vol = vol.replace(0, np.nan)

    score = pred_mu / vol
    if long_only:
        score = score.clip(lower=0)

    # pick top-k factors
    top = score.sort_values(ascending=False).head(k_top)
    if not np.isfinite(top).any() or top.abs().sum() == 0:
        w = pd.Series(1.0 / len(pred_mu), index=pred_mu.index)
    else:
        z = top / top.abs().sum()
        w = pd.Series(0.0, index=pred_mu.index).add(z, fill_value=0.0)

    # turnover buffer
    if prev_w is not None and (w - prev_w).abs().sum() < epsilon:
        return prev_w
    return w.fillna(0)
