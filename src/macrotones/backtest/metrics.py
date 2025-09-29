import numpy as np, pandas as pd

def ann_factor(ret_m):
    return 12 * ret_m.mean()

def ann_vol(ret_m):
    return np.sqrt(12) * ret_m.std(ddof=0)

def sharpe(ret_m, rf_m=None):
    er = ret_m if rf_m is None else (ret_m - rf_m)
    s = er.mean() / er.std(ddof=0)
    return float(np.sqrt(12) * s)

def max_drawdown(ret_m):
    eq = (1 + ret_m).cumprod()
    roll_max = eq.cummax()
    dd = eq/roll_max - 1
    return dd.min()

def summary(ret_m, rf_m=None):
    return {
        "AnnRet": ann_factor(ret_m),
        "AnnVol": ann_vol(ret_m),
        "Sharpe_excess": sharpe(ret_m, rf_m),
        "MaxDD": max_drawdown(ret_m)
    }
