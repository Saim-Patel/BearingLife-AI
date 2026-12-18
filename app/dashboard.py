"""PRONOSTIA diagnostics, custom CSV analyzer, and model evaluation views."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from app.components.bearing_twin import render_bearing_digital_twin
from app.components.metrics_cards import render_kpi_card, render_stage_advisory
from app.simulation import _plot_live_waveforms_and_spectrum
from src.data_loader import (
    ACC_SAMPLING_RATE_HZ,
    STAGE_LABELS,
    discover_pronostia_bearings,
    read_accelerometer_csv,
)
from src.feature_extraction import extract_snapshot_features


@st.cache_data(show_spinner=False)
def load_eval_artifacts(results_dir_str: str) -> Dict[str, object]:
    """Load pre-computed real PRONOSTIA evaluation metrics and trajectories."""
    results_dir = Path(results_dir_str)
    eval_dir = results_dir / "evaluation"
    payload: Dict[str, object] = {}

    metrics_path = eval_dir / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            payload["metrics"] = json.load(f)

    for name in (
        "test_trajectories",
        "model_comparison",
        "per_bearing_metrics",
        "phm2012_truncation_scores",
        "feature_importance",
        "bearing_catalog",
    ):
        csv_path = eval_dir / f"{name}.csv"
        if csv_path.exists():
            payload[name] = pd.read_csv(csv_path)

    return payload


def _load_sample_waveform_npz(assets_dir: Path, key: str) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """Load a compact real PRONOSTIA sample snapshot bundled for cloud deployment."""
    npz_path = assets_dir / "pronostia_sample_snapshots.npz"
    if not npz_path.exists():
        return None
    data = np.load(npz_path, allow_pickle=False)
    h_key = f"{key}_h"
    v_key = f"{key}_v"
    if h_key in data and v_key in data:
        rpm = float(data[f"{key}_rpm"][0]) if f"{key}_rpm" in data else 1800.0
        return data[h_key], data[v_key], rpm
    return None


def render_pronostia_diagnostics(results_dir: Path, data_root: Path, assets_dir: Path) -> None:
    """Render interactive run-to-failure diagnostics on unseen PRONOSTIA test bearings."""
    artifacts = load_eval_artifacts(str(results_dir))
    traj_df: Optional[pd.DataFrame] = artifacts.get("test_trajectories")
    per_bearing_df: Optional[pd.DataFrame] = artifacts.get("per_bearing_metrics")

    if traj_df is None or traj_df.empty:
        st.warning("Evaluation trajectory file not found. Run `python src/train.py` first.")
        return

    st.markdown("### PRONOSTIA Unseen Test Bearing Diagnostics & Replay")
    st.caption(
        "Inspect real run-to-failure vibration trajectories from the held-out IEEE PHM 2012 "
        "`Full_Test_Set` (11 bearings never seen during training)."
    )

    bearing_ids = sorted(traj_df["bearing_id"].unique().tolist())
    sel_col1, sel_col2 = st.columns([1.2, 2.2])
    with sel_col1:
        selected_bearing = st.selectbox("Select PRONOSTIA Test Bearing", bearing_ids, index=0)
    b_df = traj_df[traj_df["bearing_id"] == selected_bearing].sort_values("snapshot_idx").reset_index(drop=True)

    with sel_col2:
        snap_idx = st.slider(
            "Scrub Lifecycle Snapshot Index",
            min_value=0,
            max_value=len(b_df) - 1,
            value=int(0.72 * (len(b_df) - 1)),
            help="Slide through the real experiment timeline from initial healthy operation to failure.",
        )

    row = b_df.iloc[snap_idx]
    rpm = float(row["rpm"])
    load_n = float(row["load_n"])
    actual_hi = float(row["health_index"]) * 100.0
    pred_hi = float(row["pred_hi"]) * 100.0
    pred_std = float(row["pred_std"]) * 100.0
    pred_rul_min = float(row["pred_rul_sec"]) / 60.0
    actual_rul_min = float(row["rul_sec"]) / 60.0
    stage_id = int(row["pred_stage"])
    stage_label = STAGE_LABELS.get(stage_id, "Healthy")
    rms_g = float(row["hv_rms_combined"])
    kurt_val = float(max(row["h_kurtosis"], row["v_kurtosis"]))
    temp_val = float(row["temp_c"]) if pd.notna(row.get("temp_c")) else 42.0 + 0.35 * (100.0 - pred_hi)

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("AI Health Index", f"{pred_hi:.1f}%", f"Actual: {actual_hi:.1f}% (±{pred_std:.1f}%)", accent="#00D4FF")
    with k2:
        render_kpi_card("Predicted RUL", f"{pred_rul_min:.1f} min", f"Actual RUL: {actual_rul_min:.1f} min", accent="#2EE59D")
    with k3:
        render_kpi_card("Elapsed Time", f"{float(row['elapsed_sec'])/60.0:.1f} min", f"Snapshot {snap_idx+1}/{len(b_df)}", accent="#38BDF8")
    with k4:
        render_kpi_card("Combined RMS", f"{rms_g:.3f} g", f"Kurtosis: {kurt_val:.2f}", accent="#FFB84D")
    with k5:
        render_kpi_card("Operating Regime", f"{rpm:.0f} RPM", f"Load: {load_n:.0f} N (Cond {int(row['condition_id'])})", accent="#A78BFA")

    st.markdown("<div style='height: 0.5rem'></div>", unsafe_allow_html=True)

    c_left, c_right = st.columns([1.0, 1.45])
    with c_left:
        render_bearing_digital_twin(
            rpm=rpm,
            load_n=load_n,
            health_index_pct=pred_hi,
            predicted_rul_min=pred_rul_min,
            rms_g=rms_g,
            kurtosis_val=kurt_val,
            temp_c=temp_val,
            stage_id=stage_id,
            stage_label=stage_label,
            fault_mode=f"PRONOSTIA {selected_bearing}",
            is_running=True,
            height=405,
        )
        render_stage_advisory(stage_id, fault_hint=f"Real PRONOSTIA {selected_bearing} @ {float(row['elapsed_sec']):.0f}s")

    with c_right:
        t_min = b_df["elapsed_sec"].to_numpy() / 60.0
        fig_hi = go.Figure()
        fig_hi.add_trace(
            go.Scatter(
                x=t_min,
                y=np.clip((b_df["pred_hi"] + b_df["pred_std"]) * 100.0, 0, 100),
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig_hi.add_trace(
            go.Scatter(
                x=t_min,
                y=np.clip((b_df["pred_hi"] - b_df["pred_std"]) * 100.0, 0, 100),
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(0, 212, 255, 0.16)",
                name="AI ±1σ Band",
            )
        )
        fig_hi.add_trace(
            go.Scatter(
                x=t_min,
                y=b_df["health_index"] * 100.0,
                name="Actual Health Index (%)",
                line=dict(color="#2EE59D", width=2.3),
            )
        )
        fig_hi.add_trace(
            go.Scatter(
                x=t_min,
                y=b_df["pred_hi"] * 100.0,
                name="AI Predicted Health Index (%)",
                line=dict(color="#00D4FF", width=2.0),
            )
        )
        fig_hi.add_vline(
            x=float(row["elapsed_sec"]) / 60.0,
            line_dash="dash",
            line_color="#FF4D6D",
            line_width=1.8,
            annotation_text="Cursor",
        )
        fig_hi.update_layout(
            template="plotly_dark",
            paper_bgcolor="#131C2E",
            plot_bgcolor="#0E1626",
            title=f"{selected_bearing}: Actual vs AI-Predicted Health Index Trajectory",
            xaxis_title="Elapsed Time (min)",
            yaxis_title="Health Index (%)",
            yaxis=dict(range=[-2, 105]),
            height=300,
            margin=dict(l=40, r=20, t=42, b=35),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        )
        st.plotly_chart(fig_hi, use_container_width=True)

        # Multi-sensor biomarker trends
        fig_bio = make_subplots(specs=[[{"secondary_y": True}]])
        fig_bio.add_trace(
            go.Scatter(x=t_min, y=b_df["h_rms"], name="Horiz RMS (g)", line=dict(color="#00D4FF", width=1.6)),
            secondary_y=False,
        )
        fig_bio.add_trace(
            go.Scatter(x=t_min, y=b_df["v_rms"], name="Vert RMS (g)", line=dict(color="#FFB84D", width=1.6)),
            secondary_y=False,
        )
        fig_bio.add_trace(
            go.Scatter(x=t_min, y=b_df["h_kurtosis"], name="Horiz Kurtosis", line=dict(color="#A78BFA", width=1.4)),
            secondary_y=True,
        )
        fig_bio.add_vline(x=float(row["elapsed_sec"]) / 60.0, line_dash="dash", line_color="#FF4D6D", line_width=1.5)
        fig_bio.update_layout(
            template="plotly_dark",
            paper_bgcolor="#131C2E",
            plot_bgcolor="#0E1626",
            title=f"{selected_bearing}: Real Accelerometer Biomarkers",
            height=260,
            margin=dict(l=40, r=40, t=40, b=35),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        )
        fig_bio.update_xaxes(title_text="Elapsed Time (min)")
        fig_bio.update_yaxes(title_text="RMS (g)", secondary_y=False)
        fig_bio.update_yaxes(title_text="Kurtosis", secondary_y=True)
        st.plotly_chart(fig_bio, use_container_width=True)

    # Raw 25.6 kHz waveform inspection if local PRONOSTIA files exist
    raw_dir = data_root / "Full_Test_Set" / selected_bearing
    if raw_dir.exists():
        acc_num = int(row["snapshot_idx"]) + 1
        acc_file = raw_dir / f"acc_{acc_num:05d}.csv"
        if acc_file.exists():
            h_raw, v_raw = read_accelerometer_csv(acc_file)
            st.plotly_chart(_plot_live_waveforms_and_spectrum(h_raw, v_raw, rpm), use_container_width=True)

    if per_bearing_df is not None and not per_bearing_df.empty:
        with st.expander("Per-Bearing Quantitative Summary (Held-Out Full_Test_Set)", expanded=False):
            st.dataframe(per_bearing_df, use_container_width=True, hide_index=True)


def render_custom_csv_analyzer(predictor, assets_dir: Path) -> None:
    """Upload or load a bearing vibration CSV snapshot and run full AI diagnosis."""
    st.markdown("### Custom Accelerometer Snapshot Analyzer")
    st.caption(
        "Upload any PRONOSTIA-format CSV (`hour, min, sec, microsec, horiz_acc, vert_acc`) or "
        "2-column (`horiz_acc, vert_acc`) vibration CSV, or load a real bundled PRONOSTIA snapshot."
    )

    c1, c2, c3 = st.columns([1.4, 1.0, 1.0])
    with c1:
        uploaded = st.file_uploader("Upload Vibration CSV", type=["csv", "txt"])
    with c2:
        rpm = st.number_input("Shaft Speed (RPM)", min_value=600, max_value=3600, value=1800, step=50)
    with c3:
        load_n = st.number_input("Radial Load (N)", min_value=1000, max_value=8000, value=4000, step=100)

    sample_choice = st.radio(
        "Or test with a bundled real PRONOSTIA snapshot:",
        ["None (Use Upload)", "Bearing1_3 Healthy Start", "Bearing1_3 Mid Degradation", "Bearing1_3 Severe Fault"],
        horizontal=True,
    )

    horiz: Optional[np.ndarray] = None
    vert: Optional[np.ndarray] = None
    source_name = ""

    if uploaded is not None:
        raw_text = uploaded.getvalue().decode("utf-8", errors="ignore")
        first_line = raw_text.splitlines()[0] if raw_text else ""
        sep = ";" if (";" in first_line and "," not in first_line) else ","
        df_up = pd.read_csv(uploaded, sep=sep, header=None)
        # Drop header row if non-numeric
        first_val = pd.to_numeric(df_up.iloc[0, 0], errors="coerce")
        if pd.isna(first_val):
            df_up = df_up.iloc[1:].reset_index(drop=True)
        if df_up.shape[1] >= 6:
            horiz = pd.to_numeric(df_up.iloc[:, 4], errors="coerce").dropna().to_numpy(dtype=np.float64)
            vert = pd.to_numeric(df_up.iloc[:, 5], errors="coerce").dropna().to_numpy(dtype=np.float64)
        elif df_up.shape[1] >= 2:
            horiz = pd.to_numeric(df_up.iloc[:, 0], errors="coerce").dropna().to_numpy(dtype=np.float64)
            vert = pd.to_numeric(df_up.iloc[:, 1], errors="coerce").dropna().to_numpy(dtype=np.float64)
        source_name = uploaded.name
    elif sample_choice != "None (Use Upload)":
        key_map = {
            "Bearing1_3 Healthy Start": "healthy",
            "Bearing1_3 Mid Degradation": "moderate",
            "Bearing1_3 Severe Fault": "critical",
        }
        loaded = _load_sample_waveform_npz(assets_dir, key_map[sample_choice])
        if loaded is not None:
            horiz, vert, sample_rpm = loaded
            rpm = int(sample_rpm)
            source_name = sample_choice

    if horiz is None or vert is None or horiz.size < 32:
        st.info("Upload a CSV file or select one of the real PRONOSTIA snapshots above to inspect AI diagnostics.")
        return

    res = predictor.predict_online_snapshot(
        history_snapshots=[(horiz, vert, 1800.0)],
        rpm=float(rpm),
        load_n=float(load_n),
    )

    st.success(f"Analyzed `{source_name}` ({horiz.size} samples @ {ACC_SAMPLING_RATE_HZ} Hz)")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Predicted Health Index", f"{res.health_index_pct:.1f}%", f"±{res.uncertainty_pct:.1f}% spread", accent="#00D4FF")
    with m2:
        render_kpi_card("Estimated RUL", f"{res.predicted_rul_min:.1f} min", f"{res.predicted_rul_sec:.0f} sec", accent="#2EE59D")
    with m3:
        render_kpi_card("Degradation Stage", res.stage_label, f"Stage {res.degradation_stage} / 3", accent="#FFB84D")
    with m4:
        render_kpi_card("Combined RMS", f"{res.features.get('hv_rms_combined', 0.0):.3f} g", f"Kurtosis: {res.features.get('h_kurtosis', 0.0):.2f}", accent="#A78BFA")

    render_stage_advisory(res.degradation_stage, fault_hint=source_name)

    col_a, col_b = st.columns(2)
    with col_a:
        prob_df = pd.DataFrame(
            {"Stage": list(res.stage_probabilities.keys()), "Probability": list(res.stage_probabilities.values())}
        )
        fig_p = px.bar(
            prob_df,
            x="Stage",
            y="Probability",
            color="Stage",
            title="AI Stage Classification Probabilities",
            color_discrete_sequence=["#2EE59D", "#00D4FF", "#FFB84D", "#FF4D6D"],
        )
        fig_p.update_layout(template="plotly_dark", paper_bgcolor="#131C2E", plot_bgcolor="#0E1626", height=290, showlegend=False)
        st.plotly_chart(fig_p, use_container_width=True)

    with col_b:
        mod_df = pd.DataFrame(
            {"Model": list(res.per_model_hi_pct.keys()), "Health Index %": list(res.per_model_hi_pct.values())}
        )
        fig_m = px.bar(
            mod_df,
            x="Health Index %",
            y="Model",
            orientation="h",
            title="Per-Model Health Estimates",
            color="Model",
        )
        fig_m.update_layout(template="plotly_dark", paper_bgcolor="#131C2E", plot_bgcolor="#0E1626", height=290, showlegend=False, xaxis=dict(range=[0, 105]))
        st.plotly_chart(fig_m, use_container_width=True)

    st.plotly_chart(_plot_live_waveforms_and_spectrum(horiz, vert, float(rpm)), use_container_width=True)


def render_model_evaluation_page(results_dir: Path) -> None:
    """Display real trained model performance, PHM 2012 scores, and explainability."""
    artifacts = load_eval_artifacts(str(results_dir))
    metrics = artifacts.get("metrics")
    if not metrics:
        st.warning("Evaluation metrics not found. Run `python src/train.py` first.")
        return

    st.markdown("### Model Evaluation, Benchmarks & Feature Explainability")
    st.caption(
        f"Evaluated strictly on the real **{metrics['dataset']}** "
        f"({metrics['train_bearings']} Learning bearings / {metrics['train_snapshots']:,} snapshots -> "
        f"{metrics['test_bearings']} unseen Full_Test_Set bearings / {metrics['test_snapshots']:,} snapshots, "
        f"{metrics['n_features']} vibration/spectral features)."
    )

    test_ens = metrics["phm2012_test_set_ensemble"]
    gcv = metrics["group_cv_benchmark"]

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Test Health MAE", f"{test_ens['hi_mae_pct']:.2f}%", f"RMSE: {test_ens['hi_rmse_pct']:.2f}%", accent="#00D4FF")
    with k2:
        render_kpi_card("Test Health R²", f"{test_ens['hi_r2']:.3f}", "Unseen Full_Test_Set", accent="#2EE59D")
    with k3:
        render_kpi_card("PHM 2012 Score", f"{test_ens['official_truncation_phm_score']:.3f}", "Official truncation pts", accent="#FFB84D")
    with k4:
        render_kpi_card("Stage Accuracy", f"{test_ens['stage_accuracy']*100:.1f}%", f"Macro F1: {test_ens['stage_macro_f1']:.3f}", accent="#A78BFA")
    with k5:
        render_kpi_card("5-Fold Group CV R²", f"{gcv['hi_r2']:.3f}", f"CV MAE: {gcv['hi_mae_pct']:.2f}%", accent="#38BDF8")

    st.markdown("#### Model Comparison on Unseen PRONOSTIA `Full_Test_Set`")
    mc_df = artifacts.get("model_comparison")
    if mc_df is not None:
        st.dataframe(mc_df, use_container_width=True, hide_index=True)

    col1, col2 = st.columns(2)
    fi_df = artifacts.get("feature_importance")
    if fi_df is not None and not fi_df.empty:
        with col1:
            top_fi = fi_df.head(15).iloc[::-1]
            fig_fi = px.bar(
                top_fi,
                x="importance",
                y="feature",
                orientation="h",
                title="Top 15 Vibration & Spectral Biomarkers",
                color="importance",
                color_continuous_scale="Tealgrn",
            )
            fig_fi.update_layout(template="plotly_dark", paper_bgcolor="#131C2E", plot_bgcolor="#0E1626", height=420, coloraxis_showscale=False)
            st.plotly_chart(fig_fi, use_container_width=True)

    with col2:
        cm = np.array(test_ens["confusion_matrix"])
        labels = test_ens["stage_labels"]
        fig_cm = px.imshow(
            cm,
            x=labels,
            y=labels,
            text_auto=True,
            color_continuous_scale="Blues",
            title="4-Stage Degradation Confusion Matrix (Test Set)",
        )
        fig_cm.update_layout(template="plotly_dark", paper_bgcolor="#131C2E", plot_bgcolor="#0E1626", height=420)
        fig_cm.update_xaxes(title="Predicted Stage")
        fig_cm.update_yaxes(title="Actual Stage")
        st.plotly_chart(fig_cm, use_container_width=True)

    trunc_df = artifacts.get("phm2012_truncation_scores")
    if trunc_df is not None and not trunc_df.empty:
        st.markdown("#### Official IEEE PHM 2012 Truncation-Point Benchmark")
        st.dataframe(trunc_df, use_container_width=True, hide_index=True)

    graphs_dir = results_dir / "graphs"
    graph_files = sorted(graphs_dir.glob("*.png")) if graphs_dir.exists() else []
    if graph_files:
        with st.expander("Saved Training & Evaluation Diagnostic Plots", expanded=False):
            g_cols = st.columns(2)
            for idx, g_path in enumerate(graph_files):
                with g_cols[idx % 2]:
                    st.image(str(g_path), caption=g_path.stem.replace("_", " ").title(), use_container_width=True)
