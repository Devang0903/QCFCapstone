from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from macrotones.backtest.utils import (
    apply_trade_threshold,
    compute_slippage,
    enforce_leverage_constraints,
    is_rebalance_date,
)
from macrotones.config.schema import ConfigModel, SlippageModel, load_config
from macrotones.models.train import plot_ridge_coeffs, train_models
from macrotones.portfolio.allocators import build_weights
from macrotones.utils.seed import DEFAULT_SEED, set_global_seed

DEFAULT_CONFIG_PATH = Path("config/project.yaml")


def ann_ret(x: pd.Series) -> float:
    return float((1 + x).prod() ** (12 / len(x)) - 1)


def ann_vol(x: pd.Series) -> float:
    return float(x.std() * np.sqrt(12))


def sharpe_excess(x: pd.Series, rf: pd.Series) -> float:
    excess = x - rf
    if excess.std() == 0 or np.isnan(excess.std()):
        return np.nan
    return float((excess.mean() / excess.std()) * np.sqrt(12))


def run_backtest(
    preds: pd.DataFrame,
    ff: pd.DataFrame,
    factors: list[str],
    cfg_port: dict[str, Any],
    cfg_costs: dict[str, Any],
    rebalance_freq: str,
    trade_eps: float,
    borrow_cap: float | None,
    floor_cash: float | None,
    rf_col: str,
) -> pd.DataFrame:
    idx = preds.index
    prev_w = pd.Series(0.0, index=factors)
    rows: list[dict[str, Any]] = []

    for t in idx:
        hist_slice_full = ff.loc[:t].dropna()
        hist_slice = hist_slice_full[factors] if len(hist_slice_full) > 0 else None

        mu = preds.loc[t, factors]
        w, _turnover, score = build_weights(mu, hist_slice, cfg_port, prev_w=prev_w)
        w_series = pd.Series(w).reindex(factors).fillna(0.0)

        if not is_rebalance_date(t, rebalance_freq):
            adj_w = prev_w.copy()
            delta = adj_w - prev_w
            traded = False
        else:
            adj_w, delta, traded = apply_trade_threshold(w_series, prev_w, trade_eps)
            adj_w = enforce_leverage_constraints(adj_w, borrow_cap, floor_cash)
            delta = adj_w - prev_w

        r = ff.loc[t, factors]
        rf = float(ff.loc[t, rf_col]) if rf_col in ff.columns else 0.0
        port_gross = rf + float((adj_w * r).sum())
        slippage = compute_slippage(cfg_costs, delta, hist_slice)
        net_ret = port_gross - slippage

        rows.append(
            {
                "date": t,
                "rf": rf,
                "gross_ret": port_gross,
                "slippage": slippage,
                "net_ret": net_ret,
                "turnover": float(np.abs(delta).sum()),
                "trade_mask": bool(traded and (delta.abs() > 0).any()),
                **{f"ret_{f}": float(r[f]) for f in factors},
                **{f"w_{f}": float(adj_w.get(f, 0.0)) for f in factors},
                **{f"s_{f}": float(score.get(f, 0.0)) for f in factors},
            }
        )

        prev_w = adj_w

    return pd.DataFrame(rows).set_index("date")


def normalize_costs(cfg_costs: dict[str, Any]) -> dict[str, Any]:
    costs = dict(cfg_costs)
    if "fixed_bps" not in costs and costs.get("bps_per_turnover") is not None:
        costs["fixed_bps"] = costs.get("bps_per_turnover", 0.0)
    model_value = costs.get("slippage_model") or costs.get("model")
    if isinstance(model_value, SlippageModel):
        model = model_value
    else:
        model_str = str(model_value or SlippageModel.FIXED.value)
        if model_str.lower().startswith("slippagemodel."):
            model_str = model_str.split(".", 1)[1]
        model = SlippageModel(model_str.lower())
    costs["model"] = model.value
    if model == SlippageModel.FIXED and costs.get("fixed_bps") is None:
        costs["fixed_bps"] = 0.0
    if model == SlippageModel.VOL and costs.get("vol_k") is None:
        raise ValueError("vol_k must be provided when slippage model is 'vol'.")
    if model == SlippageModel.SPREAD and costs.get("spread_bps") is None:
        raise ValueError(
            "spread_bps must be provided when slippage model is 'spread'."
        )
    return costs


def compute_ic(preds: pd.DataFrame, ff: pd.DataFrame, factor: str) -> float:
    realized = ff[factor].shift(-1).reindex(preds.index)
    aligned = preds[factor]
    mask = aligned.notna() & realized.notna()
    if mask.sum() < 2:
        return float("nan")
    return float(aligned[mask].corr(realized[mask], method="pearson"))


def factor_ablation(
    output_dir: Path,
    base_preds: pd.DataFrame,
    ff: pd.DataFrame,
    factors: list[str],
    cfg_port: dict[str, Any],
    cfg_costs: dict[str, Any],
    rebalance_freq: str,
    trade_eps: float,
    borrow_cap: float | None,
    floor_cash: float | None,
    rf_col: str,
    base_sharpe: float,
    base_ic: dict[str, float],
) -> None:
    summaries: list[dict[str, float]] = []

    for i, factor in enumerate(factors):
        perm_preds = base_preds.copy()
        rng = np.random.default_rng(DEFAULT_SEED + i)
        perm_preds[factor] = rng.permutation(perm_preds[factor].to_numpy())

        perm_bt = run_backtest(
            perm_preds,
            ff,
            factors,
            cfg_port,
            cfg_costs,
            rebalance_freq,
            trade_eps,
            borrow_cap,
            floor_cash,
            rf_col,
        )
        perm_sharpe = sharpe_excess(perm_bt["net_ret"], perm_bt["rf"])
        perm_ic = compute_ic(perm_preds, ff, factor)
        summaries.append(
            {
                "factor": factor,
                "delta_sharpe": perm_sharpe - base_sharpe,
                "delta_ic": perm_ic - base_ic.get(factor, np.nan),
            }
        )

    output_path = output_dir / "ablation_summary.csv"
    pd.DataFrame(summaries).to_csv(output_path, index=False)
    print(f"Saved ablation summary -> {output_path}")


def save_turnover_rolling(output_dir: Path, bt: pd.DataFrame) -> None:
    rolling = bt["turnover"].rolling(window=12, min_periods=1).mean()
    output_path = output_dir / "turnover_rolling.parquet"
    rolling.to_frame(name="turnover_rolling").to_parquet(output_path)
    print(f"Saved turnover rolling metrics -> {output_path}")


def perform_hyperparam_sweep(
    config: ConfigModel,
    output_dir: Path,
    config_path: Path,
    ff: pd.DataFrame,
    factors: list[str],
    cfg_port: dict[str, Any],
    cfg_costs: dict[str, Any],
    rebalance_freq: str,
    trade_eps: float,
    borrow_cap: float | None,
    floor_cash: float | None,
    rf_col: str,
) -> None:
    alpha_grid = config.model.ridge_alpha_grid or [0.5, 1.0, 3.0, 5.0]
    temp_grid = config.portfolio.temperature_grid or [0.3, 0.5, 1.0]

    results: list[dict[str, float]] = []

    for alpha in alpha_grid:
        preds, _ = train_models(
            ridge_alpha=alpha,
            capture_coeffs=False,
            save_outputs=False,
            config_path=config_path,
        )
        preds = preds.reindex(ff.index)
        preds = preds[[*factors, rf_col]].dropna()

        for temp in temp_grid:
            port_cfg = dict(cfg_port)
            port_cfg["temperature"] = temp

            bt = run_backtest(
                preds,
                ff,
                factors,
                port_cfg,
                cfg_costs,
                rebalance_freq,
                trade_eps,
                borrow_cap,
                floor_cash,
                rf_col,
            )
            sharpe = sharpe_excess(bt["net_ret"], bt["rf"])
            ann_return = ann_ret(bt["net_ret"])
            ann_sigma = ann_vol(bt["net_ret"])
            mdd = (
                (bt["net_ret"] + 1)
                .cumprod()
                .div((bt["net_ret"] + 1).cumprod().cummax())
                - 1
            ).min()

            results.append(
                {
                    "ridge_alpha": alpha,
                    "temperature": temp,
                    "sharpe": sharpe,
                    "ann_ret": ann_return,
                    "ann_vol": ann_sigma,
                    "max_dd": float(mdd),
                }
            )

    if not results:
        return

    summary = pd.DataFrame(results)
    cleaned = summary["sharpe"].replace([np.inf, -np.inf], np.nan)
    if cleaned.notna().any():
        best_idx = cleaned.idxmax()
    else:
        best_idx = summary.index[0]
    summary["is_best"] = False
    summary.loc[best_idx, "is_best"] = True
    output = output_dir / "sweep_summary.csv"
    summary.to_csv(output, index=False)
    print(f"Saved hyperparameter sweep summary -> {output}")


def main(config_path: str | Path = DEFAULT_CONFIG_PATH) -> None:
    config_path = Path(config_path)
    config = load_config(config_path)
    processed_dir = Path(config.data.out_processed)
    raw_dir = Path(config.data.out_raw)

    set_global_seed(DEFAULT_SEED)

    preds, coeff_frames = train_models(
        capture_coeffs=True, save_outputs=True, config_path=Path(config_path)
    )
    plot_ridge_coeffs(config, coeff_frames)

    ff = pd.read_parquet(raw_dir / "ff" / "ff_monthly.parquet")
    ff.index = pd.to_datetime(ff.index)

    preds = preds.reindex(ff.index).dropna()
    factors = [
        col
        for col in ["Mkt_RF", "SMB", "HML", "UMD"]
        if col in preds.columns and col in ff.columns
    ]
    if not factors:
        raise ValueError("No overlapping factor columns found in preds vs ff.")

    cfg_port = config.portfolio.model_dump(by_alias=True)
    cfg_costs = normalize_costs(config.costs.model_dump(by_alias=True))
    rebalance_freq = config.project.rebalance
    trade_eps = float(cfg_port.get("trade_threshold", 0.0))
    borrow_cap = cfg_port.get("borrow_cap")
    floor_cash = cfg_port.get("floor_cash")
    rf_col = config.project.rf_col

    base_bt = run_backtest(
        preds,
        ff,
        factors,
        cfg_port,
        cfg_costs,
        rebalance_freq,
        trade_eps,
        borrow_cap,
        floor_cash,
        rf_col,
    )
    base_path = processed_dir / "backtest.parquet"
    base_bt.to_parquet(base_path)
    print(f"Saved backtest results -> {base_path}")

    save_turnover_rolling(processed_dir, base_bt)

    base_sharpe = sharpe_excess(base_bt["net_ret"], base_bt["rf"])
    base_ic = {factor: compute_ic(preds, ff, factor) for factor in factors}
    factor_ablation(
        processed_dir,
        preds,
        ff,
        factors,
        cfg_port,
        cfg_costs,
        rebalance_freq,
        trade_eps,
        borrow_cap,
        floor_cash,
        rf_col,
        base_sharpe,
        base_ic,
    )

    perform_hyperparam_sweep(
        config,
        processed_dir,
        Path(config_path),
        ff,
        factors,
        cfg_port,
        cfg_costs,
        rebalance_freq,
        trade_eps,
        borrow_cap,
        floor_cash,
        rf_col,
    )

    ann_return = ann_ret(base_bt["net_ret"])
    ann_sigma = ann_vol(base_bt["net_ret"])
    sharpe = base_sharpe
    mdd = (
        (base_bt["net_ret"] + 1)
        .cumprod()
        .div((base_bt["net_ret"] + 1).cumprod().cummax())
        - 1
    ).min()

    print(f"  AnnRet: {ann_return:0.4f}")
    print(f"  AnnVol: {ann_sigma:0.4f}")
    print(f"  Sharpe_excess: {sharpe:0.4f}")
    print(f"  MaxDD: {mdd:0.4f}")


if __name__ == "__main__":
    main()
