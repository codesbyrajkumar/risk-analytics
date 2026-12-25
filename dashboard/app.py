from pathlib import Path
import subprocess
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CLI = REPO_ROOT / "build-release" / "risk_analytics_cli"
DEFAULT_REPORTS = REPO_ROOT / "data" / "reports"
DEFAULT_BENCH = REPO_ROOT / "data" / "benchmark_results.csv"
DEFAULT_REAL_CSV = REPO_ROOT / "data" / "real_historical_prices.csv"
DEFAULT_SYNTH_CSV = REPO_ROOT / "data" / "sample_synthetic_prices.csv"

st.set_page_config(page_title="RiskAnalytics Dashboard", layout="wide")
st.title("RiskAnalytics — High-Performance Financial Risk Engine")

st.sidebar.header("Data & Paths")
report_dir = Path(st.sidebar.text_input("Report Directory", str(DEFAULT_REPORTS)))
bench_path = Path(st.sidebar.text_input("Benchmark CSV", str(DEFAULT_BENCH)))

if DEFAULT_CLI.exists():
    st.sidebar.divider()
    st.sidebar.header("Run C++ Engine Live")

    available_datasets = {}
    if DEFAULT_REAL_CSV.exists():
        available_datasets["Real Historical (SPY/QQQ/EFA/TLT/GLD)"] = (
            DEFAULT_REAL_CSV,
            "historical",
            "0.30,0.25,0.15,0.20,0.10",
            250,
        )
    available_datasets["Synthetic 5-Asset Stress"] = (
        DEFAULT_SYNTH_CSV,
        "synthetic",
        "",
        120,
    )

    dataset_choice = st.sidebar.selectbox("Market Dataset", list(available_datasets.keys()))
    csv_path, source_type, default_weights, default_window = available_datasets[dataset_choice]

    weights_input = st.sidebar.text_input("Weights (blank = equal)", value=default_weights)
    portfolio_value = st.sidebar.number_input(
        "Portfolio Value ($)",
        min_value=10000.0,
        max_value=1000000000.0,
        value=1000000.0,
        step=100000.0,
    )
    distribution = st.sidebar.radio(
        "Monte Carlo Distribution",
        ["gaussian", "student-t"],
        horizontal=True,
    )
    student_t_df = 5.0
    if distribution == "student-t":
        student_t_df = st.sidebar.slider(
            "Student-t Degrees of Freedom (nu)",
            min_value=2.5,
            max_value=30.0,
            value=5.0,
            step=0.5,
        )

    scenarios = st.sidebar.select_slider(
        "Monte Carlo Scenarios",
        options=[10000, 50000, 100000, 200000, 500000, 1000000],
        value=200000,
    )
    horizon = st.sidebar.slider("Horizon (Trading Days)", min_value=1, max_value=30, value=1)
    threads = st.sidebar.slider("OpenMP Threads", min_value=1, max_value=8, value=4)
    return_type = st.sidebar.selectbox("Return Type", ["simple", "log"])
    seed = st.sidebar.number_input("RNG Seed", min_value=1, value=20261226, step=1)

    if st.sidebar.button("Run RiskAnalytics CLI", type="primary", width="stretch"):
        cmd = [
            str(DEFAULT_CLI),
            "--csv",
            str(csv_path),
            "--source-type",
            source_type,
            "--portfolio-value",
            str(portfolio_value),
            "--scenarios",
            str(scenarios),
            "--horizon",
            str(horizon),
            "--threads",
            str(threads),
            "--window",
            str(default_window),
            "--return-type",
            return_type,
            "--distribution",
            distribution,
            "--df",
            str(student_t_df),
            "--seed",
            str(int(seed)),
            "--output-dir",
            str(report_dir),
        ]
        if weights_input.strip():
            cmd.extend(["--weights", weights_input.strip()])

        with st.spinner("Running C++20 RiskAnalytics engine..."):
            proc = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
        if proc.returncode == 0:
            st.sidebar.success(
                f"Simulation complete ({distribution}"
                + (f", df={student_t_df}" if distribution == "student-t" else "")
                + ")."
            )
        else:
            st.sidebar.error(proc.stderr or "CLI execution failed.")

summary_path = report_dir / "risk_summary.csv"
decomp_path = report_dir / "risk_decomposition.csv"
stress_path = report_dir / "stress_tests.csv"
bt_hist_path = report_dir / "backtest_historical.csv"
bt_param_path = report_dir / "backtest_parametric.csv"
corr_path = report_dir / "correlation_matrix.csv"
mc_dist_path = report_dir / "mc_simulated_returns.csv"

if not summary_path.exists():
    st.warning(
        "No risk reports found yet. Run `./build-release/risk_analytics_cli --output-dir data/reports` "
        "or click 'Run RiskAnalytics CLI' in the sidebar."
    )
    st.stop()

summary_df = pd.read_csv(summary_path)
source_label = summary_df["data_source"].iloc[0] if "data_source" in summary_df.columns else "Unknown"
horizon_label = int(summary_df["horizon_days"].iloc[0]) if "horizon_days" in summary_df.columns else 1
st.caption(
    f"Data Provenance: {source_label} | Horizon: {horizon_label} trading day(s) | "
    "Positive VaR / ES values represent portfolio loss"
)

tab_overview, tab_decomp, tab_stress, tab_backtest, tab_bench = st.tabs(
    ["VaR & ES Overview", "Risk Decomposition", "Stress Testing", "VaR Backtesting", "OpenMP Benchmarks"]
)

with tab_overview:
    cols = st.columns(3)
    for idx, method in enumerate(["Historical", "Parametric", "MonteCarlo"]):
        sub = summary_df[(summary_df["method"] == method) & (summary_df["confidence_level"] == 0.99)]
        if not sub.empty:
            row = sub.iloc[0]
            cols[idx].metric(
                f"{method} 99% VaR",
                f"${row['var_amount']:,.2f}",
                f"ES: ${row['es_amount']:,.2f}",
            )

    fig_var = px.bar(
        summary_df,
        x="method",
        y=["var_amount", "es_amount"],
        color_discrete_sequence=["#1f77b4", "#d62728"],
        barmode="group",
        facet_col="confidence_level",
        title="Value at Risk vs Expected Shortfall by Methodology ($)",
    )
    st.plotly_chart(fig_var, width="stretch")

    if mc_dist_path.exists():
        mc_df = pd.read_csv(mc_dist_path)
        mc95 = summary_df[(summary_df["method"] == "MonteCarlo") & (summary_df["confidence_level"] == 0.95)]
        mc99 = summary_df[(summary_df["method"] == "MonteCarlo") & (summary_df["confidence_level"] == 0.99)]
        fig_hist = px.histogram(
            mc_df,
            x="simulated_loss_amount",
            nbins=90,
            title="Monte Carlo Simulated Loss Distribution ($)",
        )
        if not mc95.empty:
            fig_hist.add_vline(
                x=float(mc95["var_amount"].iloc[0]),
                line_dash="dash",
                line_color="orange",
                annotation_text="95% VaR",
            )
        if not mc99.empty:
            fig_hist.add_vline(
                x=float(mc99["var_amount"].iloc[0]),
                line_dash="dash",
                line_color="red",
                annotation_text="99% VaR",
            )
        st.plotly_chart(fig_hist, width="stretch")

    st.dataframe(summary_df, width="stretch")

with tab_decomp:
    if decomp_path.exists():
        decomp_df = pd.read_csv(decomp_path)
        c1, c2 = st.columns(2)
        with c1:
            fig_cvar = px.bar(
                decomp_df,
                x="asset",
                y="component_var_amount",
                color="pct_var",
                title="Component 95% Parametric VaR Contribution ($)",
            )
            st.plotly_chart(fig_cvar, width="stretch")
        with c2:
            if corr_path.exists():
                corr_df = pd.read_csv(corr_path, index_col=0)
                fig_corr = px.imshow(
                    corr_df,
                    text_auto=".2f",
                    zmin=-1.0,
                    zmax=1.0,
                    color_continuous_scale="RdBu_r",
                    title="Asset Correlation Matrix",
                )
                st.plotly_chart(fig_corr, width="stretch")
        st.dataframe(decomp_df, width="stretch")

with tab_stress:
    if stress_path.exists():
        stress_df = pd.read_csv(stress_path)
        fig_stress = px.bar(
            stress_df,
            x="scenario",
            y="pnl_amount",
            color="type",
            title="Portfolio Stress Test PnL ($)",
        )
        st.plotly_chart(fig_stress, width="stretch")
        st.dataframe(stress_df, width="stretch")

with tab_backtest:
    method_choice = st.radio("Backtest Model", ["Historical", "Parametric"], horizontal=True)
    bt_file = bt_hist_path if method_choice == "Historical" else bt_param_path
    if bt_file.exists():
        bt_df = pd.read_csv(bt_file)
        exc_series = bt_df["is_exception"].astype(int)
        exceptions_df = bt_df[exc_series == 1]
        n11 = int(((exc_series.shift(1) == 1) & (exc_series == 1)).sum())

        m1, m2 = st.columns(2)
        m1.metric(
            "VaR Exceptions",
            f"{len(exceptions_df)} / {len(bt_df)}",
            f"{100.0 * len(exceptions_df) / max(1, len(bt_df)):.2f}%",
        )
        m2.metric("Consecutive Breaches (n11)", str(n11))

        fig_bt = go.Figure()
        fig_bt.add_trace(
            go.Scatter(
                x=bt_df["date"],
                y=bt_df["realized_loss"] * 100.0,
                name="Realized Loss (%)",
                mode="lines",
            )
        )
        fig_bt.add_trace(
            go.Scatter(
                x=bt_df["date"],
                y=bt_df["predicted_var_return"] * 100.0,
                name="Predicted 95% VaR (%)",
                mode="lines",
            )
        )
        fig_bt.add_trace(
            go.Scatter(
                x=exceptions_df["date"],
                y=exceptions_df["realized_loss"] * 100.0,
                name="Exceptions",
                mode="markers",
                marker=dict(color="red", size=8),
            )
        )
        fig_bt.update_layout(
            title=f"Rolling 95% {method_choice} VaR Backtest",
            yaxis_title="Loss (%)",
        )
        st.plotly_chart(fig_bt, width="stretch")

with tab_bench:
    if bench_path.exists():
        bench_df = pd.read_csv(bench_path)
        scenario_options = sorted(bench_df["scenarios"].unique())
        selected_scenarios = st.selectbox(
            "Scenario Count",
            scenario_options,
            index=len(scenario_options) - 1,
        )
        sub_b = bench_df[bench_df["scenarios"] == selected_scenarios]
        c1, c2 = st.columns(2)
        with c1:
            fig_spd = px.line(
                sub_b,
                x="threads",
                y="speedup",
                color=sub_b["assets"].astype(str),
                markers=True,
                title=f"OpenMP Speedup ({selected_scenarios:,} scenarios)",
                labels={"color": "Assets"},
            )
            st.plotly_chart(fig_spd, width="stretch")
        with c2:
            fig_tp = px.bar(
                sub_b,
                x="threads",
                y="throughput_scenarios_per_sec",
                color=sub_b["assets"].astype(str),
                barmode="group",
                title=f"Throughput (scenarios/sec, {selected_scenarios:,} scenarios)",
                labels={"color": "Assets"},
            )
            st.plotly_chart(fig_tp, width="stretch")
        st.dataframe(bench_df, width="stretch")
    else:
        st.info("Run `./build-release/risk_analytics_bench_report data/benchmark_results.csv` to populate benchmark charts.")