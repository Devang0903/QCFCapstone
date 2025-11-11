from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

try:  # noqa: F401  # pragma: no cover - optional dependency
    import openai  # type: ignore
except ImportError:  # pragma: no cover - runtime optional
    openai = None

from macrotones.datahub import cache_regime_correlation, load_regime_correlation
from macrotones.diagnostics.attribution import factor_attribution
from macrotones.utils.narrative import generate_llm_summary
from ui.components import show_plotly

SIGNIFICANCE_COLORS = {
    "p < 0.05": "#22c55e",
    "n.s.": "#94a3b8",
}


def _prepare_ic_frame(ic_summary: pd.DataFrame) -> pd.DataFrame:
    df = ic_summary.copy()
    if "factor" not in df.columns and df.index.name == "factor":
        df = df.reset_index()
    if "factor" not in df.columns:
        df = df.rename_axis("factor").reset_index()
    df = df.rename(columns={"pearson_ic": "IC"})
    if "significant" not in df.columns and "pearson_pvalue" in df.columns:
        df["significant"] = df["pearson_pvalue"] < 0.05
    if "significant" not in df.columns:
        df["significant"] = False
    df["significance_label"] = df["significant"].map(
        {True: "p < 0.05", False: "n.s."}
    )
    if "pearson_pvalue" in df.columns:
        df["pvalue_display"] = (
            df["pearson_pvalue"].fillna(1.0).clip(upper=0.9).round(3)
        )
    else:
        df["pvalue_display"] = "n/a"
    if "pearson_pvalue" in df.columns:
        df["Signal Quality"] = np.where(
            (df["IC"].abs() < 0.1) | (df["pearson_pvalue"] > 0.05),
            "Weak",
            "Strong",
        )
    else:
        df["Signal Quality"] = np.where(df["IC"].abs() < 0.1, "Weak", "Strong")
    return df


def quintile_portfolios(signal: pd.Series, fwd_ret: pd.Series) -> pd.Series:
    df = pd.DataFrame({"signal": signal, "fwd": fwd_ret}).dropna()
    if df.empty or df["signal"].nunique() < 5:
        return pd.Series(dtype=float)
    try:
        buckets = pd.qcut(df["signal"], 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
    except ValueError:
        return pd.Series(dtype=float)
    return df.groupby(buckets)["fwd"].mean()


def _quintile_section(bt: pd.DataFrame) -> None:
    score_cols = [col for col in bt.columns if col.startswith("s_")]
    if not score_cols:
        st.info("Signal columns not available for quintile test.")
        return
    factors = sorted(col.replace("s_", "") for col in score_cols)
    selected = st.selectbox("Quintile Test Factor", factors, index=0)
    signal = bt[f"s_{selected}"]
    ret_col = f"ret_{selected}"
    if ret_col not in bt.columns:
        st.warning(f"Forward return column {ret_col} missing.")
        return
    quintile = quintile_portfolios(signal, bt[ret_col].shift(-1))
    if quintile.empty:
        st.info("Insufficient signal diversity for quintile buckets.")
        return
    q_fig = px.bar(
        quintile,
        x=quintile.index,
        y=quintile.values,
        title=f"{selected} Q1–Q5 Forward Returns",
        color=quintile.values,
        color_continuous_scale="Turbo",
    )
    q_fig.update_layout(xaxis_title="Quintile", yaxis_title="Return")
    show_plotly(q_fig)


def _factor_stability(bt: pd.DataFrame) -> pd.DataFrame:
    weights = bt.filter(like="w_")
    if weights.empty:
        return pd.DataFrame()
    stability = (weights.var() / weights.abs().mean()).to_frame("FSI")
    stability.index = [col.replace("w_", "") for col in stability.index]
    stability = stability.reset_index().rename(columns={"index": "factor"})
    stability = stability.sort_values("FSI")
    return stability


def _rolling_beta(bt: pd.DataFrame) -> px.line | None:
    weights = bt.filter(like="w_")
    returns = bt.filter(like="ret_")
    if weights.empty or returns.empty:
        return None
    rolling = weights.rolling(12, min_periods=3).mean()
    rolling.index = pd.to_datetime(rolling.index)
    rolling.columns = [col.replace("w_", "") for col in rolling.columns]
    fig = px.line(rolling, title="Rolling β(t) (12M EMA)")
    fig.update_layout(xaxis_title="Date", yaxis_title="β")
    return fig


def _ic_significance_heatmap(ic_rolling: pd.DataFrame) -> px.imshow | None:
    if ic_rolling.empty:
        return None
    df = ic_rolling.copy()
    df.index = pd.to_datetime(df.index)
    df = df.loc["2000":]
    if df.empty:
        return None
    decade = (df.index.year // 10) * 10
    counts = {}
    for factor in df.columns:
        series = df[factor].abs() >= 0.1
        grouped = series.groupby(decade).sum()
        counts[factor] = grouped
    heat = pd.DataFrame(counts).fillna(0).astype(int)
    heat.index = heat.index.astype(str)
    fig = px.imshow(
        heat,
        text_auto=True,
        color_continuous_scale="Blues",
        title="IC Significance Count by Decade",
        labels={"x": "Factor", "y": "Decade", "color": "Count"},
    )
    return fig


def _attribution_section(bt: pd.DataFrame) -> pd.DataFrame:
    return_cols = [col for col in bt.columns if col.startswith("ret_")]
    weight_cols = [col for col in bt.columns if col.startswith("w_")]
    if not return_cols or not weight_cols:
        st.info("Attribution requires ret_* and w_* columns.")
        return pd.DataFrame()
    returns = bt[return_cols]
    weights = bt[weight_cols]
    aligned_returns = returns.copy()
    aligned_returns.columns = [col.replace("ret_", "") for col in aligned_returns.columns]
    aligned_weights = weights.copy()
    aligned_weights.columns = [col.replace("w_", "") for col in aligned_weights.columns]
    common = sorted(set(aligned_returns.columns) & set(aligned_weights.columns))
    if not common:
        st.info("No overlapping factors for attribution.")
        return pd.DataFrame()
    attribution = factor_attribution(aligned_returns[common], aligned_weights[common])
    st.dataframe(attribution, width="stretch")
    st.download_button(
        "📊 Download Attribution Table",
        data=attribution.to_csv(),
        file_name="attribution_summary.csv",
    )
    attr_plot = attribution.reset_index()
    first_col = attr_plot.columns[0]
    attr_plot = attr_plot.rename(columns={first_col: "year"})
    attr_fig = px.bar(
        attr_plot,
        x="year",
        y="sum",
        title="Yearly Contribution (Sharpe-scaled)",
        color="sum",
        color_continuous_scale="RdBu",
    )
    attr_fig.update_layout(xaxis_title="Year", yaxis_title="Contribution")
    show_plotly(attr_fig)
    return attribution


def _regime_correlation_heatmap(
    llm_log: pd.DataFrame,
) -> px.imshow | None:
    cached = load_regime_correlation()
    if cached is not None:
        corr = cached
    else:
        if llm_log.empty or not {"mri", "nlp_regime"} <= set(llm_log.columns):
            return None
        df = llm_log[["mri", "nlp_regime"]].dropna()
        if df.empty:
            return None
        corr = df.corr()
        cache_regime_correlation(corr)
    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu",
        title="Macro vs NLP Regime Correlation",
    )
    return fig


def _case_studies(llm_log: pd.DataFrame) -> None:
    if llm_log.empty or not {"mri", "nlp_regime", "date"} <= set(llm_log.columns):
        st.info("Regime case studies unavailable.")
        return
    df = llm_log.dropna(subset=["mri", "nlp_regime"]).copy()
    if df.empty:
        st.info("Regime case studies unavailable.")
        return
    df["divergence"] = (df["mri"] - df["nlp_regime"]).abs()
    cases = df.nlargest(3, "divergence")
    if cases.empty:
        st.info("No significant macro–tone divergences detected.")
        return
    for _, row in cases.iterrows():
        st.info(
            f"**{pd.Timestamp(row['date']).strftime('%b %Y')}** — "
            f"Macro regime: {row['mri']:.2f}, NLP tone: {row['nlp_regime']:.2f} "
            f"(Δ={row['divergence']:.2f})."
        )


def render(
    ic_summary: pd.DataFrame,
    ic_rolling: pd.DataFrame,
    ablation: pd.DataFrame,
    sweep: pd.DataFrame,
    backtest: pd.DataFrame,
    macro_panel: pd.DataFrame,
    llm_log: pd.DataFrame,
    alpha_hint: float | None = None,
) -> None:
    ic_df = pd.DataFrame()
    cols = st.columns(2, gap="large")
    if not ic_summary.empty:
        ic_df = _prepare_ic_frame(ic_summary)
        cols[0].subheader("Information Coefficients")
        cols[0].dataframe(ic_df, width="stretch")
        cols[0].download_button(
            "📄 Download IC Table",
            data=ic_df.to_csv(index=False),
            file_name="ic_summary.csv",
        )
        fig = px.bar(
            ic_df,
            x="factor",
            y="IC",
            color="significance_label",
            color_discrete_map=SIGNIFICANCE_COLORS,
            title="IC by Factor (p < 0.05 highlighted)",
        )
        show_plotly(fig)
    else:
        cols[0].info("IC summary not available.")
        ic_df = pd.DataFrame()

    if not ic_rolling.empty:
        ic_rolling.index = pd.to_datetime(ic_rolling.index)
        filtered = ic_rolling.loc["2010":]
        fig = px.line(filtered, title="Rolling IC (36M, 2010–2025)")
        fig.update_layout(xaxis_title="Date", yaxis_title="IC")
        show_plotly(fig)
        heatmap = _ic_significance_heatmap(ic_rolling)
        if heatmap is not None:
            show_plotly(heatmap)
    else:
        cols[1].info("Rolling IC file not found.")

    st.divider()
    subcols = st.columns(2, gap="large")
    if not ablation.empty:
        subcols[0].subheader("Factor Ablation")
        subcols[0].dataframe(ablation, width="stretch")
        ablation_fig = px.bar(
            ablation,
            x="factor",
            y="delta_sharpe",
            color="delta_sharpe",
            color_continuous_scale="RdBu",
            title="ΔSharpe by Factor",
        )
        show_plotly(ablation_fig)
    else:
        subcols[0].info("Ablation summary not available.")

    if not sweep.empty:
        subcols[1].subheader("Hyperparameter Sweep")
        subcols[1].dataframe(sweep, width="stretch")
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
        if alpha_hint is not None:
            sweep_fig.add_vline(
                x=alpha_hint,
                line_dash="dash",
                line_color="#facc15",
                annotation_text=f"α={alpha_hint:.2f}",
                annotation_position="top left",
            )
        show_plotly(sweep_fig)
    else:
        subcols[1].info("Sweep summary not available.")

    st.divider()
    st.subheader("Quintile Payoff")
    _quintile_section(backtest)

    st.subheader("Factor Attribution")
    attribution_df = _attribution_section(backtest)

    stability_df = _factor_stability(backtest)
    if not stability_df.empty:
        st.subheader("Factor Stability Index")
        st.dataframe(stability_df, width="stretch")
        if st.checkbox("Show rolling β(t)"):
            beta_fig = _rolling_beta(backtest)
            if beta_fig is not None:
                show_plotly(beta_fig)


    if not llm_log.empty:
        st.subheader("Regime Correlation")
        corr_fig = _regime_correlation_heatmap(llm_log)
        if corr_fig is not None:
            show_plotly(corr_fig)
        st.subheader("Regime Case Studies")
        _case_studies(llm_log)

    if not ic_df.empty or (attribution_df is not None and not attribution_df.empty):
        if st.checkbox("Generate Narrative Summary"):
            if openai is None or not getattr(openai, "api_key", None):
                st.warning(
                    "OpenAI integration unavailable. Using offline summary instead."
                )
            summary = generate_llm_summary(ic_df, attribution_df)
            st.markdown(summary)
            st.download_button(
                "📝 Download Narrative",
                data=summary.encode("utf-8"),
                file_name="diagnostics_narrative.txt",
            )
