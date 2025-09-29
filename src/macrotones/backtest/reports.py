# src/macrotones/backtest/reports.py
import yaml, pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

CFG = yaml.safe_load(open("config/project.yaml"))
PRO = Path(CFG["data"]["out_processed"])

def main():
    bt = pd.read_parquet(PRO / "backtest.parquet")
    eq = (1 + bt["port_ret"]).cumprod()
    mkt = (1 + bt["Mkt_RF"]).cumprod()

    # equity curve
    plt.figure()
    eq.plot(label="MacroTone")
    mkt.plot(label="Mkt_RF")
    plt.legend(); plt.title("Equity Curve"); plt.tight_layout()
    plt.savefig(PRO / "equity_curve.png"); plt.close()

    # rolling 12m Sharpe (excess)
    excess = bt["port_ret"] - bt["rf"]
    roll = (excess.rolling(12).mean() / excess.rolling(12).std()) * (12**0.5)
    plt.figure()
    roll.plot()
    plt.title("Rolling 12m Sharpe (excess)"); plt.tight_layout()
    plt.savefig(PRO / "rolling_sharpe.png"); plt.close()

    print("Saved plots to:", PRO)

if __name__ == "__main__":
    main()
