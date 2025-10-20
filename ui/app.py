from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from macrotones.api import loader
from macrotones.backtest.engine import run_backtest, normalize_costs
from macrotones.config.schema import ConfigModel

st.set_page_config(page_title="MacroTone", layout="wide")


# --- Dark theme hardening & typography ---
def _dark_css():
    import streamlit as st

    st.markdown(
        """
        <style>
          :root {
            --mt-bg: #0b1220;
            --mt-panel: #0f172a;
            --mt-text: #e5e7eb;
            --mt-muted: #94a3b8;
            --mt-accent: #60a5fa;
          }
          html, body, [data-testid="stAppViewContainer"] {
            color: var(--mt-text) !important;
            background: var(--mt-bg) !important;
          }
          [data-testid="stSidebar"] {
            background: var(--mt-panel) !important;
          }
          /* make headings readable & consistent */
          h1, h2, h3, h4, h5, h6,
          .stMarkdown, .stText, .stCaption {
            color: var(--mt-text) !important;
          }
          /* metrics look like polished cards */
          .mt-kpi {
            background: var(--mt-panel);
            border: 1px solid rgba(148,163,184,.2);
            border-radius: 14px;
            padding: 14px 16px;
          }
          .mt-kpi-title {
            font-size: .85rem;
            color: var(--mt-muted);
            margin-bottom: 6px;
          }
          .mt-kpi-value {
            font-size: 1.9rem;
            font-weight: 700;
            letter-spacing: .2px;
          }
          /* images/plots on dark */
          .js-plotly-plot,
          .vega-embed,
          svg text {
            fill: var(--mt-text) !important;
            color: var(--mt-text) !important;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


_dark_css()

TEXT_COLOR = "#e5e7eb"
GRID_COLOR = "#1f2937"
PLOTLY_CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["select2d", "lasso2d"],
    "responsive": True,
    "scrollZoom": False,
}
PLOTLY_LAYOUT_DARK = {
    "font": {"color": TEXT_COLOR},
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
}


def show_plotly(fig: go.Figure) -> None:
    fig.update_layout(**PLOTLY_LAYOUT_DARK)
    st.plotly_chart(fig, config=PLOTLY_CONFIG)


def apply_plot_theme(fig: go.Figure, margin: dict | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        font={"color": TEXT_COLOR, "family": "'Inter', sans-serif"},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=margin or {"l": 10, "r": 20, "t": 60, "b": 10},
        legend={
            "bgcolor": "rgba(15,18,32,0.8)",
            "bordercolor": GRID_COLOR,
            "font": {"color": TEXT_COLOR},
        },
    )
    fig.update_xaxes(color=TEXT_COLOR, gridcolor=GRID_COLOR, zeroline=False)
    fig.update_yaxes(color=TEXT_COLOR, gridcolor=GRID_COLOR, zeroline=False)
    return fig


def _config_picker() -> Path:
    configs = loader.list_configurations()
    default_path = loader.DEFAULT_CONFIG
    options = list(configs.keys()) if configs else []
    if default_path.exists() and default_path.stem not in configs:
        configs[default_path.stem] = default_path
        options.append(default_path.stem)
    if not options:
        st.error("No configuration YAML files were found under ./config.")
        st.stop()
    is_default = default_path.stem in options
    default_index = options.index(default_path.stem) if is_default else 0
    selected = st.sidebar.selectbox("Configuration", options, index=default_index)
    return configs[selected]


def _load_all(config_path: Path) -> dict[str, pd.DataFrame | Path | dict]:
    cfg = loader._load_config(config_path)
    backtest = loader.load_backtest(config_path)
    ic_summary = loader.load_ic_summary(config_path)
    ic_rolling = loader.load_ic_rolling(config_path)
    ablation = loader.load_ablation(config_path)
    sweep = loader.load_sweep(config_path)
    turnover = loader.load_turnover(config_path)
    regime_summary = loader.load_regime_summary(config_path)
    regime_coverage = loader.load_regime_coverage(config_path)
    images = loader.get_report_images(config_path)
    assets = loader.get_report_assets(config_path)
    return {
        "cfg": cfg,
        "backtest": backtest,
        "ic_summary": ic_summary,
        "ic_rolling": ic_rolling,
        "ablation": ablation,
        "sweep": sweep,
        "turnover": turnover,
        "regime_summary": regime_summary,
        "regime_coverage": regime_coverage,
        "images": images,
        "assets": assets,
    }


@st.cache_data(show_spinner=False)
def get_data(config_path: str) -> dict:
    return _load_all(Path(config_path))


def format_number(value: float, pct: bool = False) -> str:
    if pd.isna(value):
        return "-"
    return f"{value:.1%}" if pct else f"{value:,.2f}"


def kpi_card(title: str, value: str) -> None:
    import streamlit as st

    st.markdown(
        f"""
        <div class="mt-kpi">
          <div class="mt-kpi-title">{title}</div>
          <div class="mt-kpi-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --- TEARSHEET RENDERING ------------------------------------------------------
def render_tearsheet_large(
    img_path: Path, html_path: Path | None = None
) -> None:
    st.markdown("### Tearsheet")
    container = st.container()
    with container:
        st.image(str(img_path), caption=None, width="stretch", output_format="PNG")
        cols = st.columns([1, 1, 1])
        with cols[0]:
            st.caption("High-level performance overview")
        if html_path and html_path.exists():
            with cols[2]:
                st.link_button("Open full HTML report ↗︎", str(html_path))


def compute_metrics(bt: pd.DataFrame, cfg: ConfigModel) -> dict[str, float]:
    if bt.empty:
        return {}
    net, rf = loader.get_return_series(bt, cfg)
    cum = (1 + net).cumprod()
    drawdown = cum / cum.cummax() - 1
    ann_ret = (1 + net).prod() ** (12 / len(net)) - 1 if len(net) else float("nan")
    ann_vol = net.std(ddof=0) * (12**0.5)
    excess = net - rf
    sharpe = float("nan")
    if excess.std(ddof=0) not in (0, float("nan")):
        sharpe = (excess.mean() / excess.std(ddof=0)) * (12**0.5)
    return {
        "Annual Return": ann_ret,
        "Annual Volatility": ann_vol,
        "Sharpe (Excess)": sharpe,
        "Max Drawdown": drawdown.min(),
        "Cumulative Return": cum.iloc[-1] - 1,
    }


def rolling_sharpe_excess(
    ret: pd.Series, window: int = 12, min_window: int = 3
) -> pd.Series:
    r = ret.dropna()
    if r.empty:
        return r
    roll_mean = r.rolling(window, min_periods=min_window).mean()
    roll_std = r.rolling(window, min_periods=min_window).std(ddof=0)
    sharpe = (roll_mean / roll_std) * np.sqrt(12)
    return sharpe.replace([np.inf, -np.inf], np.nan)


def overview_page(
    bt: pd.DataFrame,
    cfg: ConfigModel,
    images: dict[str, Path | None],
    assets: dict[str, Path | None],
    config_path: Path,
) -> None:
    if bt.empty:
        st.warning("Backtest results are not available for this configuration.")
        return
    metrics = compute_metrics(bt, cfg)
    net, rf = loader.get_return_series(bt, cfg)
    cum = (1 + net).cumprod()
    drawdown = cum / cum.cummax() - 1
    roll_sharpe = rolling_sharpe_excess(net - rf)
    market_curve = loader.load_market_series(cum.index, config_path)
    market_equity = (1 + market_curve.fillna(0.0)).cumprod()

    cols = st.columns(5, gap="small")
    kpis = [
        ("Annual Return", metrics.get("Annual Return"), True),
        ("Annual Volatility", metrics.get("Annual Volatility"), True),
        ("Sharpe (Excess)", metrics.get("Sharpe (Excess)"), False),
        ("Max Drawdown", metrics.get("Max Drawdown"), True),
        ("Cumulative Return", metrics.get("Cumulative Return"), True),
    ]
    for col, (title, val, pct) in zip(cols, kpis, strict=False):
        with col:
            kpi_card(title, format_number(val, pct))

    eq_fig = go.Figure()
    eq_fig.add_trace(
        go.Scatter(
            x=cum.index,
            y=cum.values,
            name="Strategy",
            line={"color": "#60a5fa", "width": 3},
        )
    )
    eq_fig.add_trace(
        go.Scatter(
            x=market_equity.index,
            y=market_equity.values,
            name="Market",
            line={"color": "#fbbf24", "width": 2, "dash": "dash"},
        )
    )
    eq_fig.update_layout(title="Equity Curve")
    apply_plot_theme(eq_fig)
    show_plotly(eq_fig)

    tearsheet_png = assets.get("tearsheet")
    report_html = assets.get("report_html")

    if tearsheet_png:
        render_tearsheet_large(tearsheet_png, report_html)

    col_left2, col_right2 = st.columns(2)
    with col_left2:
        dd_fig = go.Figure()
        dd_fig.add_trace(
            go.Scatter(
                x=drawdown.index,
                y=drawdown.values,
                fill="tozeroy",
                line={"color": "#f97316"},
                name="Drawdown",
            )
        )
        dd_fig.update_layout(title="Drawdown")
        apply_plot_theme(dd_fig)
        show_plotly(dd_fig)

    with col_right2:
        rs_fig = go.Figure()
        rs_fig.add_trace(
            go.Scatter(
                x=roll_sharpe.index,
                y=roll_sharpe.values,
                line={"color": "#34d399"},
            )
        )
        rs_fig.update_layout(title="Rolling Sharpe (min window 3, target 12)")
        apply_plot_theme(rs_fig)
        show_plotly(rs_fig)


@st.cache_data(show_spinner=False)
def _load_preds_and_ff(config_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str], ConfigModel]:
    cfg = loader._load_config(config_path)
    processed = Path(cfg.data.out_processed)
    raw = Path(cfg.data.out_raw)
    preds_path = processed / "preds.parquet"
    ff_path = raw / "ff" / "ff_monthly.parquet"
    if not preds_path.exists() or not ff_path.exists():
        return pd.DataFrame(), pd.DataFrame(), [], cfg
    preds = pd.read_parquet(preds_path)
    ff = pd.read_parquet(ff_path)
    ff.index = pd.to_datetime(ff.index)
    preds = preds.reindex(ff.index).dropna()
    factors = [
        col
        for col in ["Mkt_RF", "SMB", "HML", "UMD"]
        if col in preds.columns and col in ff.columns
    ]
    return preds, ff, factors, cfg


def interactive_page(config_path: Path) -> None:
    st.subheader("Interactive Backtest (no files are written)")
    preds, ff, factors, cfg = _load_preds_and_ff(config_path)
    if preds.empty or ff.empty or not factors:
        st.info(
            "Predictions or raw FF data not found. Please run: PYTHONPATH=src uv run make report"
        )
        return

    with st.form("interactive-controls"):
        cols = st.columns(3)
        with cols[0]:
            allocator = st.selectbox("Allocator", ["softmax", "topk", "proportional"], index=0)
            long_only = st.checkbox("Long only", value=True)
            hold_cash_threshold = st.slider("Hold-cash threshold (τ)", 0.0, 0.20, 0.05, 0.01)
            trade_eps = st.slider("Trade threshold (epsilon)", 0.0, 0.05, float(cfg.portfolio.trade_threshold), 0.005)
        with cols[1]:
            temperature = st.slider("Softmax temperature", 0.05, 2.0, 0.5, 0.05)
            k_top = st.slider("Top-K (if topk)", 1, 3, 2)
            smooth_lambda = st.slider("Weight smoothing λ", 0.0, 0.9, 0.5, 0.05)
        with cols[2]:
            risk_target_ann = st.slider("Risk target (ann)", 0.0, 0.25, 0.10, 0.01)
            weight_cap = st.slider("Per-factor cap", 0.1, 1.0, 0.6, 0.05)
            cost_bps = st.slider("Cost per month (bps)", 0, 50, int(cfg.costs.bps_per_turnover or 8), 1)

        run = st.form_submit_button("Run backtest")

    if not run:
        st.caption("Adjust parameters and click Run backtest.")
        return

    # Build config dictionaries
    cfg_port = cfg.portfolio.model_dump(by_alias=True)
    cfg_port.update(
        {
            "allocator": allocator,
            "long_only": bool(long_only),
            "k_top": int(k_top),
            "temperature": float(temperature),
            "hold_cash_threshold": float(hold_cash_threshold),
            "smooth_lambda": float(smooth_lambda),
            "risk_target_ann": float(risk_target_ann),
            "weight_cap": float(weight_cap),
        }
    )
    cfg_costs = normalize_costs({"bps_per_turnover": float(cost_bps)})

    rebalance_freq = cfg.project.rebalance
    borrow_cap = cfg_port.get("borrow_cap")
    floor_cash = cfg_port.get("floor_cash")
    rf_col = cfg.project.rf_col

    bt = run_backtest(
        preds,
        ff,
        factors,
        cfg_port,
        cfg_costs,
        rebalance_freq,
        float(trade_eps),
        borrow_cap,
        floor_cash,
        rf_col,
    )

    metrics = compute_metrics(bt, cfg)
    cols = st.columns(5, gap="small")
    for col, (title, val, pct) in zip(
        cols,
        [
            ("Annual Return", metrics.get("Annual Return"), True),
            ("Annual Volatility", metrics.get("Annual Volatility"), True),
            ("Sharpe (Excess)", metrics.get("Sharpe (Excess)"), False),
            ("Max Drawdown", metrics.get("Max Drawdown"), True),
            ("Cumulative Return", metrics.get("Cumulative Return"), True),
        ],
        strict=False,
    ):
        with col:
            kpi_card(title, format_number(val, pct))

    net, rf = loader.get_return_series(bt, cfg)
    cum = (1 + net).cumprod()
    drawdown = cum / cum.cummax() - 1

    eq_fig = go.Figure()
    eq_fig.add_trace(go.Scatter(x=cum.index, y=cum.values, name="Strategy", line={"color": "#60a5fa", "width": 3}))
    eq_fig.update_layout(title="Equity Curve (Interactive Run)")
    apply_plot_theme(eq_fig)
    show_plotly(eq_fig)

    dd_fig = go.Figure()
    dd_fig.add_trace(go.Scatter(x=drawdown.index, y=drawdown.values, fill="tozeroy", line={"color": "#f97316"}, name="Drawdown"))
    dd_fig.update_layout(title="Drawdown (Interactive Run)")
    apply_plot_theme(dd_fig)
    show_plotly(dd_fig)

    # Optional: show weights heatmap
    weights = bt.filter(like="w_")
    if not weights.empty:
        heatmap = px.imshow(
            weights.T,
            aspect="auto",
            color_continuous_scale="RdBu",
            origin="lower",
            labels={"x": "Date", "y": "Factor", "color": "Weight"},
        )
        heatmap.update_layout(title="Weights Heatmap (Interactive Run)")
        apply_plot_theme(heatmap)
        show_plotly(heatmap)

def signals_page(bt: pd.DataFrame, turnover: pd.DataFrame) -> None:
    if bt.empty:
        st.info("Signals and weights unavailable - backtest file missing.")
        return
    weights = bt.filter(like="w_")
    scores = bt.filter(like="s_")

    if not weights.empty:
        weights_reset = weights.reset_index()
        date_col = weights_reset.columns[0]
        weights_long = weights_reset.rename(columns={date_col: "Date"}).melt(
            "Date", var_name="Factor", value_name="Weight"
        )
        weights_long["Date"] = pd.to_datetime(weights_long["Date"])
        fig = px.line(
            weights_long,
            x="Date",
            y="Weight",
            color="Factor",
            color_discrete_sequence=px.colors.qualitative.Antique,
        )
        fig.update_layout(title="Portfolio Weights")
        apply_plot_theme(fig)
        fig.update_layout(
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "xanchor": "right",
                "x": 1,
            }
        )
        show_plotly(fig)

        heatmap = px.imshow(
            weights.T,
            aspect="auto",
            color_continuous_scale="RdBu",
            origin="lower",
            labels={"x": "Date", "y": "Factor", "color": "Weight"},
        )
        heatmap.update_layout(title="Weights Heatmap")
        apply_plot_theme(heatmap)
        show_plotly(heatmap)
    else:
        st.info("Weight columns not available (expected columns prefixed with w_).")

    if not scores.empty:
        scores_reset = scores.reset_index()
        date_col = scores_reset.columns[0]
        scores_long = scores_reset.rename(columns={date_col: "Date"}).melt(
            "Date", var_name="Factor", value_name="Score"
        )
        scores_long["Date"] = pd.to_datetime(scores_long["Date"])
        fig = px.line(
            scores_long,
            x="Date",
            y="Score",
            color="Factor",
            color_discrete_sequence=px.colors.qualitative.Pastel,
        )
        fig.update_layout(title="Signal Scores")
        apply_plot_theme(fig)
        show_plotly(fig)
    else:
        st.info("Signal columns not available (expected columns prefixed with s_).")

    if not turnover.empty:
        turn_df = turnover.copy()
        turn_df.index = pd.to_datetime(turn_df.index)
        fig = px.line(
            turn_df,
            x=turn_df.index,
            y="turnover_rolling",
            title="Rolling Turnover",
            color_discrete_sequence=["#f472b6"],
        )
        apply_plot_theme(fig)
        fig.update_layout(xaxis_title="Date", yaxis_title="Turnover")
        show_plotly(fig)
    else:
        st.info("Rolling turnover parquet not found.")


def diagnostics_page(
    ic_summary: pd.DataFrame,
    ic_rolling: pd.DataFrame,
    ablation: pd.DataFrame,
    sweep: pd.DataFrame,
) -> None:
    cols = st.columns(2)
    if not ic_summary.empty:
        cols[0].subheader("Information Coefficients")
        cols[0].dataframe(ic_summary)
    else:
        cols[0].info("IC summary not available.")

    if not ic_rolling.empty:
        ic_rolling.index = pd.to_datetime(ic_rolling.index)
        fig = px.line(
            ic_rolling,
            x=ic_rolling.index,
            y=ic_rolling.columns,
            title="Rolling IC (36M)",
        )
        apply_plot_theme(fig)
        show_plotly(fig)
    else:
        cols[1].info("Rolling IC file not found.")

    st.divider()
    subcols = st.columns(2)
    if not ablation.empty:
        subcols[0].subheader("Factor Ablation")
        subcols[0].dataframe(ablation)
        ablation_fig = px.bar(
            ablation,
            x="factor",
            y="delta_sharpe",
            color="delta_sharpe",
            color_continuous_scale="RdBu",
            title="ΔSharpe by Factor",
        )
        apply_plot_theme(ablation_fig)
        show_plotly(ablation_fig)
    else:
        subcols[0].info("Ablation summary not available.")

    if not sweep.empty:
        subcols[1].subheader("Hyperparameter Sweep")
        subcols[1].dataframe(sweep)
        sweep_fig = px.scatter(
            sweep,
            x="temperature",
            y="sharpe",
            color="ridge_alpha",
            size="ann_ret",
            hover_data=["ann_vol", "max_dd"],
            color_continuous_scale="Turbo",
            title="Sharpe by Hyperparameters",
        )
        apply_plot_theme(sweep_fig)
        show_plotly(sweep_fig)
    else:
        subcols[1].info("Sweep summary not available.")


def nlp_regimes_page(config_path: Path, images: dict[str, Path | None]) -> None:
    regime_summary = loader.load_latest_regime(config_path)
    regime_coverage = loader.load_latest_regime_coverage(config_path)
    st.subheader("Monthly Coverage")
    if regime_coverage.empty:
        st.info("Regime coverage table not available.")
    else:
        st.dataframe(regime_coverage)

    st.subheader("Regime Summary")
    if regime_summary.empty:
        st.info("Regime summary CSV not found.")
    else:
        st.dataframe(regime_summary)

    if images.get("regime"):
        st.subheader("Regime Return Distribution")
        st.image(str(images["regime"]), width="stretch")
    else:
        st.info("Regime boxplot image not found.")


def main() -> None:
    config_path = _config_picker()
    with st.spinner("Loading analytics..."):
        data = get_data(str(config_path.resolve()))

    bt = data["backtest"]
    cfg = data["cfg"]

    tabs = st.tabs(["Overview", "Signals & Weights", "Diagnostics", "NLP Regimes", "Interactive"])

    with tabs[0]:
        overview_page(bt, cfg, data["images"], data["assets"], config_path)

    with tabs[1]:
        signals_page(bt, data["turnover"])

    with tabs[2]:
        diagnostics_page(
            data["ic_summary"],
            data["ic_rolling"],
            data["ablation"],
            data["sweep"],
        )

    with tabs[3]:
        nlp_regimes_page(config_path, data["images"])

    with tabs[4]:
        interactive_page(config_path)


if __name__ == "__main__":
    main()
