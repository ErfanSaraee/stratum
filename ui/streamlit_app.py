"""Interactive Streamlit MLOps, XGBoost Prompt Router, FinOps & PSI Data Drift Dashboard."""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ml.drift_monitor import drift_monitor  # noqa: E402
from app.ml.router_engine import ml_router_engine  # noqa: E402
from app.models.telemetry import DriftStatus  # noqa: E402
from app.schemas.routing import PromptRoutingRequest  # noqa: E402

st.set_page_config(
    page_title="Predictive ML LLM Router & FinOps Gateway",
    page_icon="🧠",
    layout="wide",
)

PRESET_PROMPTS: dict[str, dict[str, object]] = {
    "Scenario 1: Complex Distributed Systems & Code Generation (Routes to TIER 3)": {
        "prompt": (
            "Write an asynchronous Python FastAPI middleware using Redis token-bucket rate limiting, "
            "SQLAlchemy 2.0 async session pooling, and prove its amortized time complexity O(1) "
            "under concurrent coroutines with deadlock prevention:\n"
            "```python\nasync def dispatch(request, call_next):\n    async with session.begin():\n        pass\n```"
        ),
        "expected_output_tokens": 1100,
        "latency_sla_ms": 4500.0,
    },
    "Scenario 2: Simple Greeting & Short FAQ (Routes to TIER 1 - 99% Cost Saved!)": {
        "prompt": "Hello! Can you translate 'Good morning, welcome to our team' into French?",
        "expected_output_tokens": 60,
        "latency_sla_ms": 800.0,
    },
    "Scenario 3: Moderate Business Email & RAG Summary (Routes to TIER 2 Flash)": {
        "prompt": (
            "Summarize the quarterly product roadmap milestones for the engineering leadership team, "
            "highlighting key Q3 delivery dates, customer onboarding metrics, and support SLA targets "
            "in four concise bullet points."
        ),
        "expected_output_tokens": 350,
        "latency_sla_ms": 2000.0,
    },
    "Scenario 4: Token-Stuffing Anomaly & Impossible SLA Attack (Triggers IsolationForest Alert!)": {
        "prompt": (
            "def async class SELECT JOIN WHERE prove theorem eigenvalue matrix complexity O(n) "
            "optimize differential stochastic bayesian distributed consensus deadlock " * 140
        ),
        "expected_output_tokens": 7800,
        "latency_sla_ms": 180.0,
    },
}


def main() -> None:
    st.title("🧠 Predictive ML-Driven LLM Router, FinOps & Drift Observatory")
    st.caption(
        "**Stack:** `XGBoost Classifier & Regressor` • `Scikit-Learn IsolationForest` • "
        "`Population Stability Index (PSI) Drift Engine` • `FastMCP Server` • `FastAPI`"
    )

    metrics = ml_router_engine.get_current_metrics()

    # --- Sidebar Controls ---
    with st.sidebar:
        st.header("⚙️ MLOps & Router Controls")
        selected_label = st.selectbox(
            "Select Prompt Scenario:",
            options=list(PRESET_PROMPTS.keys()),
        )
        preset = PRESET_PROMPTS[selected_label]

        prompt_text = st.text_area(
            "Input Prompt Payload",
            value=str(preset["prompt"]),
            height=150,
        )
        expected_out = st.slider(
            "Expected Output Tokens",
            min_value=32,
            max_value=8192,
            # type: ignore[arg-type]
            value=int(preset["expected_output_tokens"]),
            step=32,
        )
        sla_ms = st.slider(
            "Latency SLA Target (ms)",
            min_value=150.0,
            max_value=10000.0,
            value=float(preset["latency_sla_ms"]),  # type: ignore[arg-type]
            step=50.0,
        )

        route_btn = st.button(
            "🚀 Execute ML Routing & FinOps Audit", type="primary", use_container_width=True)

        st.divider()
        st.subheader("📡 MLOps Data Drift Simulator")
        simulate_drift = st.toggle(
            "Inject Severe Covariate Shift (PSI Drift Alert)", value=False)

        if st.button("🔄 Retrain XGBoost & IsolationForest Pipeline", use_container_width=True):
            with st.spinner("Retraining XGBoost Classifier, Regressor & IsolationForest on 2,500 samples..."):
                metrics = ml_router_engine.train_and_persist()
                st.success(f"Retrained Model {metrics.model_version}!")

    # Run routing prediction (auto-run on first load so dashboard is immediately populated!)
    if route_btn or "last_decision" not in st.session_state:
        req = PromptRoutingRequest(
            prompt=prompt_text,
            expected_output_tokens=expected_out,
            latency_sla_ms=sla_ms,
        )
        st.session_state["last_decision"] = ml_router_engine.predict_route(req)

    decision = st.session_state["last_decision"]

    # --- Top KPI Banner ---
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Selected LLM Tier",
              decision.selected_tier.value.replace("TIER_", "T"))
    k2.metric("XGBoost Confidence",
              f"{decision.routing_confidence * 100:.1f}%")
    k3.metric(
        "Predicted Latency (p95)",
        f"{decision.predicted_latency_ms:.0f} ms",
        delta="SLA OK ✅" if decision.sla_compliant else "SLA BREACH ⚠️",
        delta_color="normal" if decision.sla_compliant else "inverse",
    )
    k4.metric(
        "FinOps Cost Savings",
        f"{decision.savings_percentage:.1f}%",
        delta=f"-${decision.cost_saved_usd:.5f} saved/req",
    )
    k5.metric(
        "IsolationForest Audit",
        "ANOMALY 🚨" if decision.is_anomaly else "NORMAL 🛡️",
        delta=f"score: {decision.anomaly_score:.3f}",
        delta_color="inverse" if decision.is_anomaly else "normal",
    )

    st.info(
        f"**🎯 Recommended Target Model:** `{decision.recommended_model_name}`  |  "
        f"**Detected Domain:** `{decision.domain_category}`  |  "
        f"**Estimated Cost:** `${decision.estimated_cost_usd:.6f}` *(vs Frontier Baseline `${decision.baseline_frontier_cost_usd:.6f}`)*"
    )

    st.divider()

    # --- Row 1: XGBoost Class Probabilities & Feature Importances ---
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("🎯 1. XGBoost Multi-Class Tier Probabilities")
        prob_df = pd.DataFrame(
            {
                "LLM Tier": list(decision.tier_probabilities.keys()),
                "Probability": [v * 100 for v in decision.tier_probabilities.values()],
            }
        )
        fig_prob = px.bar(
            prob_df,
            x="Probability",
            y="LLM Tier",
            orientation="h",
            text=prob_df["Probability"].map(lambda x: f"{x:.1f}%"),
            color="LLM Tier",
            color_discrete_sequence=["#10B981", "#3B82F6", "#8B5CF6"],
        )
        fig_prob.update_layout(height=280, xaxis_range=[
                               0, 105], showlegend=False)
        st.plotly_chart(fig_prob, use_container_width=True)

        st.markdown("**🔬 Extracted 8-Dimensional Feature Vector (`<1ms`):**")
        st.json(decision.extracted_features.model_dump(mode="json"))

    with c2:
        st.subheader("📊 2. XGBoost Global Feature Importances & Evaluation")
        imp_df = pd.DataFrame(
            {
                "Feature": list(metrics.feature_importances.keys()),
                "Importance": list(metrics.feature_importances.values()),
            }
        ).sort_values("Importance", ascending=True)

        fig_imp = px.bar(
            imp_df,
            x="Importance",
            y="Feature",
            orientation="h",
            text=imp_df["Importance"].map(lambda x: f"{x:.3f}"),
            color="Importance",
            color_continuous_scale="Tealgrn",
        )
        fig_imp.update_layout(height=280, coloraxis_showscale=False)
        st.plotly_chart(fig_imp, use_container_width=True)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Classifier ROC-AUC",
                  f"{metrics.classifier_roc_auc_ovr:.4f}")
        m2.metric("Macro F1-Score", f"{metrics.classifier_macro_f1:.4f}")
        m3.metric("Latency R² Score", f"{metrics.regressor_r2_score:.4f}")
        m4.metric("Latency MAE", f"{metrics.regressor_mae_ms:.1f} ms")

    st.divider()

    # --- Row 2: Population Stability Index (PSI) Data Drift Monitor ---
    st.subheader(
        "📡 3. MLOps Data Drift Observatory (Population Stability Index - PSI)")
    baseline_df = ml_router_engine.get_baseline_dataframe()
    prod_window_df = drift_monitor.simulate_production_window(
        baseline_df=baseline_df,
        inject_severe_drift=simulate_drift,
        n_samples=300,
    )
    drift_report = drift_monitor.evaluate_drift(
        baseline_df=baseline_df, current_df=prod_window_df)

    if drift_report.overall_status == DriftStatus.CRITICAL_DRIFT:
        st.error(
            f"🚨 **CRITICAL DATA DRIFT DETECTED (Overall PSI = {drift_report.overall_psi_score:.4f} >= 0.25):** "
            "Significant covariate shift in incoming prompt distributions. Automated XGBoost retraining recommended!"
        )
    else:
        st.success(
            f"✅ **Distribution Healthy (Overall PSI = {drift_report.overall_psi_score:.4f} < 0.10):** "
            "Production prompt features align closely with the baseline training distribution."
        )

    drift_rows = [item.model_dump(mode="json")
                  for item in drift_report.feature_drift_breakdown]
    drift_df = pd.DataFrame(drift_rows)

    fig_psi = go.Figure()
    fig_psi.add_trace(
        go.Bar(
            x=drift_df["feature_name"],
            y=drift_df["psi_score"],
            marker_color=[
                "#EF4444" if val >= 0.25 else (
                    "#F59E0B" if val >= 0.10 else "#10B981")
                for val in drift_df["psi_score"]
            ],
            text=drift_df["psi_score"].map(lambda x: f"PSI: {x:.3f}"),
            textposition="outside",
        )
    )
    fig_psi.add_hline(
        y=0.25,
        line_dash="dash",
        line_color="#EF4444",
        annotation_text="Critical Retraining Threshold (PSI = 0.25)",
    )
    fig_psi.add_hline(
        y=0.10,
        line_dash="dot",
        line_color="#F59E0B",
        annotation_text="Warning Threshold (PSI = 0.10)",
    )
    fig_psi.update_layout(
        height=320,
        yaxis_title="Population Stability Index (PSI)",
        xaxis_title="Engineered Feature",
        yaxis_range=[0, max(float(drift_df["psi_score"].max()) * 1.25, 0.35)],
    )
    st.plotly_chart(fig_psi, use_container_width=True)


if __name__ == "__main__":
    main()
