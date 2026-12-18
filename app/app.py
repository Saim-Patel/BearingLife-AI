"""Main Streamlit entrypoint for BearingLife AI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.metrics_cards import inject_custom_css
from app.dashboard import (
    render_custom_csv_analyzer,
    render_model_evaluation_page,
    render_pronostia_diagnostics,
)
from app.simulation import render_simulation_workspace
from src.prediction import BearingLifePredictor

ARTIFACTS_DIR = PROJECT_ROOT / "models" / "model_artifacts"
RESULTS_DIR = PROJECT_ROOT / "results"
DATA_ROOT = PROJECT_ROOT / "data" / "pronostia"
ASSETS_DIR = PROJECT_ROOT / "assets"


@st.cache_resource(show_spinner="Loading trained BearingLife AI models...")
def get_predictor(artifacts_dir_str: str) -> BearingLifePredictor:
    """Load trained classical ML + PyTorch DL ensemble once per app worker."""
    return BearingLifePredictor(artifacts_dir_str)


def main() -> None:
    st.set_page_config(
        page_title="BearingLife AI | Industrial Predictive Maintenance",
        page_icon="⚙️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    # Header Banner
    st.markdown(
        """
        <div class="scada-header">
            <div>
                <div class="scada-title">BearingLife AI &middot; Predictive Maintenance &amp; RUL Prognostics</div>
                <div class="scada-subtitle">
                    Interactive Digital Twin · 25.6 kHz Signal Processing · Hybrid ML &amp; PyTorch Temporal CNN+GRU on IEEE PHM 2012 PRONOSTIA
                </div>
            </div>
            <div style="text-align:right; font-size:0.8rem; color:#2EE59D; font-weight:600;">
                ● SYSTEM ONLINE &middot; REAL PRONOSTIA WEIGHTS LOADED
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not (ARTIFACTS_DIR / "metadata.json").exists():
        st.error(
            "Model artifacts not found in `models/model_artifacts/`. "
            "Run `python src/train.py` to train and export the models."
        )
        st.stop()

    predictor = get_predictor(str(ARTIFACTS_DIR))

    # Sidebar Architecture & System Telemetry
    with st.sidebar:
        st.markdown("## BearingLife AI")
        st.caption("Industrial Rotating Machinery RUL Suite")
        page = st.radio(
            "Workspace",
            [
                "1. Live Bearing Digital Twin",
                "2. PRONOSTIA Test Diagnostics",
                "3. Custom CSV Snapshot Analyzer",
                "4. Model Benchmarks & Explainability",
            ],
            index=0,
        )

        st.divider()
        st.markdown("#### Active Ensemble Weights")
        for m_name, weight in predictor.ensemble_weights.items():
            st.markdown(f"- `{m_name}`: **{weight * 100:.1f}%**")

        metrics_path = RESULTS_DIR / "evaluation" / "metrics.json"
        if metrics_path.exists():
            with open(metrics_path, "r", encoding="utf-8") as f:
                m_data = json.load(f)
            ens_m = m_data.get("phm2012_test_set_ensemble", {})
            st.divider()
            st.markdown("#### Verified Test Performance")
            st.metric("Unseen Test Health R²", f"{ens_m.get('hi_r2', 0.0):.3f}")
            st.metric("Unseen Test Health MAE", f"{ens_m.get('hi_mae_pct', 0.0):.2f}%")
            st.metric("Degradation Stage Acc", f"{ens_m.get('stage_accuracy', 0.0)*100:.1f}%")

        st.divider()
        st.caption(
            "Dataset: FEMTO-ST PRONOSTIA (IEEE PHM 2012). "
            "Hardware: NSK 6804DD (13 balls, 25.6 kHz dual-axis Dytran 3035B)."
        )

    if page.startswith("1."):
        render_simulation_workspace(predictor, DATA_ROOT)
    elif page.startswith("2."):
        render_pronostia_diagnostics(RESULTS_DIR, DATA_ROOT, ASSETS_DIR)
    elif page.startswith("3."):
        render_custom_csv_analyzer(predictor, ASSETS_DIR)
    else:
        render_model_evaluation_page(RESULTS_DIR)


if __name__ == "__main__":
    main()
