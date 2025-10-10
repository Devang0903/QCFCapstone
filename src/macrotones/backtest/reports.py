from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

CFG = yaml.safe_load(open("config/project.yaml"))
PRO = Path(CFG["data"]["out_processed"])


def get_market_series(bt_index):
    # 1) try in backtest.parquet
    bt = pd.read_parquet(PRO / "backtest.parquet")
    for col in ["Mkt_RF", "market", "mkt_rf", "market_excess"]:
        if col in bt.columns:
            return bt[col].reindex(bt_index)
    # 2) fallback to FF file
    ff = pd.read_parquet("data/raw/ff/ff_monthly.parquet")
    ff.index = pd.to_datetime(ff.index)
    return ff["Mkt_RF"].reindex(bt_index)


def main():
    bt = pd.read_parquet(PRO / "backtest.parquet")
    bt.index = pd.to_datetime(bt.index)

    # Define strategy returns
    strat = (
        bt["strategy_excess"]
        if "strategy_excess" in bt.columns
        else (
            bt["strategy"] - bt.get("RF", 0.0)
            if "strategy" in bt.columns
            else (
                bt.filter(like="ret").iloc[:, 0]
                if len(bt.filter(like="ret").columns) > 0
                else bt["port_ret"]
            )
        )
    )

    # Compute curves
    mkt = get_market_series(bt.index).fillna(0.0)
    eq_strat = (1 + strat.fillna(0.0)).cumprod()
    eq_mkt = (1 + mkt.fillna(0.0)).cumprod()

    # equity curve
    plt.figure()
    eq_strat.plot(label="MacroTone")
    eq_mkt.plot(label="Market")
    plt.legend()
    plt.title("Equity Curve")
    plt.tight_layout()
    plt.savefig(PRO / "equity_curve.png")
    plt.close()

    # rolling 12m Sharpe (excess)
    excess = strat - bt.get("rf", 0.0)
    roll = (excess.rolling(12).mean() / excess.rolling(12).std()) * (12**0.5)
    plt.figure()
    roll.plot()
    plt.title("Rolling 12m Sharpe (excess)")
    plt.tight_layout()
    plt.savefig(PRO / "rolling_sharpe.png")
    plt.close()

    print("Saved plots to:", PRO)


if __name__ == "__main__":
    main()
