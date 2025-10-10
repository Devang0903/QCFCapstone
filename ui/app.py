from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from macrotones.api import loader
from macrotones.config.schema import ConfigModel

st.set_page_config(
    page_title="MacroTone Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

THEME_LIGHT = {
    "bg": "#ffffff",
    "panel": "#f8fafc",
    "text": "#0f172a",
    "grid": "#e2e8f0",
    "accent": "#6366f1",
}

THEME_DARK = {
    "bg": "#0b1220",
    "panel": "#111c32",
    "text": "#e2e8f0",
    "grid": "#1f2937",
    "accent": "#60a5fa",
}

THEME = THEME_LIGHT.copy()


def inject_css() -> None:
    st.markdown(
        """
        <style>
        /* Improve global contrast */
        html, body, [data-testid="stAppViewContainer"] {
            color: #0f172a;
            background: #f8fafc;
        }
        /* Cards / metric blocks */
        .metric, .stMetric { color: #0f172a !important; }
        .metric-container {
            background: rgba(255, 255, 255, 0.95);
            padding: 16px;
            border-radius: 16px;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
            border: 1px solid #e2e8f0;
        }
        /* Tabs and headers */
        .stTabs [data-baseweb="tab"] { font-weight: 600; color: #0f172a; }
        .stTabs [data-baseweb="tab"][aria-selected="true"] {
            background: linear-gradient(135deg, #6366f1, #8b5cf6);
            color: #ffffff;
        }
        /* Remove opacity wash on sidebar/info boxes */
        .stAlert, .stSidebar, .stContainer { opacity: 1.0; }
        /* Plot captions/legends */
        .js-plotly-plot .legendtext, .vega-embed, .stMarkdown {
            color: #0f172a !important;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_css()

mode = st.sidebar.toggle("Dark mode", value=False)
if mode:
    st.markdown(
        """
        <style>
        html, body, [data-testid="stAppViewContainer"] {
            color: #e2e8f0;
            background: #0b1220;
        }
        .stTabs [data-baseweb="tab"] {
            color: #e2e8f0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    THEME = THEME_DARK.copy()
else:
    THEME = THEME_LIGHT.copy()


def apply_plot_theme(fig: go.Figure, margin: dict | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        font={"color": THEME["text"], "family": "'Inter', sans-serif"},
        paper_bgcolor=THEME["bg"],
        plot_bgcolor=THEME["panel"],
        margin=margin or {"l": 10, "r": 20, "t": 60, "b": 10},
        legend={"bgcolor": "rgba(255,255,255,0.6)", "bordercolor": THEME["grid"]},
    )
    fig.update_xaxes(color=THEME["text"], gridcolor=THEME["grid"], zeroline=False)
    fig.update_yaxes(color=THEME["text"], gridcolor=THEME["grid"], zeroline=False)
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
    }


@st.cache_data(show_spinner=False)
def get_data(config_path: str) -> dict:
    return _load_all(Path(config_path))


def format_number(value: float, pct: bool = False) -> str:
    if pd.isna(value):
        return "-"
    return f"{value:.1%}" if pct else f"{value:,.2f}"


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


def rolling_sharpe_series(
    excess: pd.Series, window: int = 12, min_window: int = 3
) -> pd.Series:
    series = excess.dropna()
    if series.empty:
        return series
    roll_mean = series.rolling(window, min_periods=min_window).mean()
    roll_std = series.rolling(window, min_periods=min_window).std(ddof=0)
    sharpe = (roll_mean / roll_std) * np.sqrt(12)
    return sharpe.replace([np.inf, -np.inf], np.nan)


def overview_page(
    bt: pd.DataFrame,
    cfg: ConfigModel,
    images: dict[str, Path | None],
    config_path: Path,
) -> None:
    if bt.empty:
        st.warning("Backtest results are not available for this configuration.")
        return
    metrics = compute_metrics(bt, cfg)
    net, rf = loader.get_return_series(bt, cfg)
    cum = (1 + net).cumprod()
    drawdown = cum / cum.cummax() - 1
    roll_sharpe = rolling_sharpe_series(net - rf)
    market_curve = loader.load_market_series(cum.index, config_path)
    market_equity = (1 + market_curve.fillna(0.0)).cumprod()

    with st.container():
        col1, col2, col3, col4, col5 = st.columns(5)
        for col, (label, value, pct) in zip(
            [col1, col2, col3, col4, col5],
            [
                ("Annual Return", metrics.get("Annual Return"), True),
                ("Annual Volatility", metrics.get("Annual Volatility"), True),
                ("Sharpe (Excess)", metrics.get("Sharpe (Excess)"), False),
                ("Max Drawdown", metrics.get("Max Drawdown"), True),
                ("Cumulative Return", metrics.get("Cumulative Return"), True),
            ],
            strict=False,
        ):
            col.markdown('<div class="metric-container">', unsafe_allow_html=True)
            col.metric(label, format_number(value, pct))
            col.markdown("</div>", unsafe_allow_html=True)

    col_left, col_right = st.columns((2, 1))
    with col_left:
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
        st.plotly_chart(eq_fig, width="stretch")

    with col_right:
        tear_path = images.get("tearsheet")
        if tear_path:
            st.image(str(tear_path), caption="Tearsheet", width="stretch")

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
        st.plotly_chart(dd_fig, width="stretch")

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
        st.plotly_chart(rs_fig, width="stretch")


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
        st.plotly_chart(fig, width="stretch")

        heatmap = px.imshow(
            weights.T,
            aspect="auto",
            color_continuous_scale="RdBu",
            origin="lower",
            labels={"x": "Date", "y": "Factor", "color": "Weight"},
        )
        heatmap.update_layout(title="Weights Heatmap")
        apply_plot_theme(heatmap)
        st.plotly_chart(heatmap, width="stretch")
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
        st.plotly_chart(fig, width="stretch")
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
        st.plotly_chart(fig, width="stretch")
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
        cols[0].dataframe(ic_summary, use_container_width=True)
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
        cols[1].plotly_chart(fig, width="stretch")
    else:
        cols[1].info("Rolling IC file not found.")

    st.divider()
    subcols = st.columns(2)
    if not ablation.empty:
        subcols[0].subheader("Factor Ablation")
        subcols[0].dataframe(ablation, use_container_width=True)
        ablation_fig = px.bar(
            ablation,
            x="factor",
            y="delta_sharpe",
            color="delta_sharpe",
            color_continuous_scale="RdBu",
            title="ΔSharpe by Factor",
        )
        apply_plot_theme(ablation_fig)
        subcols[0].plotly_chart(ablation_fig, width="stretch")
    else:
        subcols[0].info("Ablation summary not available.")

    if not sweep.empty:
        subcols[1].subheader("Hyperparameter Sweep")
        subcols[1].dataframe(sweep, use_container_width=True)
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
        subcols[1].plotly_chart(sweep_fig, width="stretch")
    else:
        subcols[1].info("Sweep summary not available.")


def nlp_regimes_page(config_path: Path, images: dict[str, Path | None]) -> None:
    regime_summary = loader.load_latest_regime(config_path)
    regime_coverage = loader.load_latest_regime_coverage(config_path)
    st.subheader("Monthly Coverage")
    if regime_coverage.empty:
        st.info("Regime coverage table not available.")
    else:
        st.dataframe(regime_coverage, use_container_width=True)

    st.subheader("Regime Summary")
    if regime_summary.empty:
        st.info("Regime summary CSV not found.")
    else:
        st.dataframe(regime_summary, use_container_width=True)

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

    tabs = st.tabs(["Overview", "Signals & Weights", "Diagnostics", "NLP Regimes"])

    with tabs[0]:
        overview_page(bt, cfg, data["images"], config_path)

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


if __name__ == "__main__":
    main()
