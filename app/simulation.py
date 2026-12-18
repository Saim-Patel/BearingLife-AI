"""Interactive industrial bearing simulation, signal synthesis, and live AI twin."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from app.components.bearing_twin import render_bearing_digital_twin
from app.components.metrics_cards import render_kpi_card, render_stage_advisory
from src.data_loader import (
    ACC_SAMPLING_RATE_HZ,
    ACC_SAMPLES_PER_FILE,
    SNAPSHOT_INTERVAL_SEC,
    STAGE_LABELS,
    assign_degradation_stage,
    bearing_fault_frequencies,
    discover_pronostia_bearings,
    read_accelerometer_csv,
)
from src.feature_extraction import add_causal_temporal_features, extract_snapshot_features
from src.preprocessing import compute_envelope, sanitize_signal

FAULT_MODES = [
    "Natural Multi-Mode Wear",
    "Outer Race Spall (BPFO)",
    "Inner Race Defect (BPFI)",
    "Rolling Element Defect (BSF)",
    "Thermal / Lubrication Starvation",
]

CONDITION_PRESETS = {
    "Cond 1: 1800 RPM / 4000 N": (1, 1800.0, 4000.0, 14000.0),
    "Cond 2: 1650 RPM / 4200 N": (2, 1650.0, 4200.0, 10000.0),
    "Cond 3: 1500 RPM / 5000 N": (3, 1500.0, 5000.0, 7500.0),
}


def synthesize_bearing_snapshot(
    wear_fraction: float,
    rpm: float,
    load_n: float,
    fault_mode: str,
    step_idx: int,
    shock_boost: float = 0.0,
    noise_level: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Generate physics-informed 25.6 kHz dual-axis vibration burst and temperature.

    Models shaft rotation harmonics, structural resonance impacts modulated by
    BPFO/BPFI/BSF/FTF fault frequencies, and PRONOSTIA-like exponential wear growth.
    """
    rng = np.random.default_rng(seed=10_000 + step_idx * 37)
    n = ACC_SAMPLES_PER_FILE
    fs = ACC_SAMPLING_RATE_HZ
    t = np.arange(n, dtype=np.float64) / fs

    w = float(np.clip(wear_fraction, 0.0, 1.0))
    sev = np.clip((w ** 1.8) + shock_boost, 0.0, 1.35)
    load_scale = load_n / 4000.0
    freqs = bearing_fault_frequencies(rpm)
    fr = freqs["fr"]

    # Baseline healthy shaft vibration + broadband floor
    base_amp = (0.18 + 0.08 * load_scale) * (1.0 + 0.8 * sev)
    h_base = base_amp * (
        0.55 * np.sin(2 * np.pi * fr * t + 0.3)
        + 0.25 * np.sin(2 * np.pi * 2.0 * fr * t + 1.1)
        + 0.15 * np.sin(2 * np.pi * 140.0 * t)
    )
    v_base = base_amp * (
        0.45 * np.cos(2 * np.pi * fr * t)
        + 0.22 * np.sin(2 * np.pi * 2.0 * fr * t + 0.4)
        + 0.15 * np.cos(2 * np.pi * 140.0 * t)
    )

    # Periodic bearing impact trains exciting high-frequency structural resonances
    def _impact_train(fault_freq: float, carrier_hz: float, decay_rate: float, amp: float) -> np.ndarray:
        if amp <= 1e-4:
            return np.zeros(n, dtype=np.float64)
        period_samples = max(int(fs / max(fault_freq, 1.0)), 8)
        sig = np.zeros(n, dtype=np.float64)
        phase_offset = (step_idx * 17) % period_samples
        burst_len = min(140, period_samples)
        tau = np.arange(burst_len, dtype=np.float64) / fs
        ringing = np.exp(-decay_rate * tau) * np.sin(2 * np.pi * carrier_hz * tau)
        for pos in range(phase_offset, n, period_samples):
            end = min(pos + burst_len, n)
            jitter = rng.uniform(0.8, 1.25)
            sig[pos:end] += amp * jitter * ringing[: end - pos]
        return sig

    # Fault-specific harmonic emphasis
    bpfo_weight = 1.0 if ("Outer" in fault_mode or "Natural" in fault_mode) else 0.25
    bpfi_weight = 1.0 if ("Inner" in fault_mode or "Natural" in fault_mode) else 0.25
    bsf_weight = 1.0 if ("Rolling" in fault_mode or "Natural" in fault_mode) else 0.2
    therm_weight = 1.5 if "Thermal" in fault_mode else 0.5

    imp_strength = max(0.0, sev - 0.08) * (4.8 * load_scale)
    h_imp = (
        _impact_train(freqs["BPFO"], 3400.0, 260.0, imp_strength * bpfo_weight * 0.9)
        + _impact_train(freqs["BPFI"], 5800.0, 320.0, imp_strength * bpfi_weight * 0.75)
        + _impact_train(freqs["BSF"], 4600.0, 290.0, imp_strength * bsf_weight * 0.65)
    )
    v_imp = (
        _impact_train(freqs["BPFO"], 3400.0, 260.0, imp_strength * bpfo_weight * 1.05)
        + _impact_train(freqs["BPFI"], 5800.0, 320.0, imp_strength * bpfi_weight * 0.65)
        + _impact_train(freqs["BSF"], 4600.0, 290.0, imp_strength * bsf_weight * 0.70)
    )

    # High-frequency broadband scuffing noise during severe wear / lubrication starvation
    noise_sigma = (0.09 + 0.65 * (sev ** 1.7) * therm_weight) * noise_level * load_scale
    h_noise = rng.normal(0.0, noise_sigma, size=n)
    v_noise = rng.normal(0.0, noise_sigma * 0.95, size=n)

    horiz = h_base + h_imp + h_noise
    vert = v_base + v_imp + v_noise

    # Simulated RTD PT100 housing temperature (C)
    temp_c = 34.0 + 4.0 * load_scale + (22.0 + 18.0 * therm_weight) * (sev ** 1.3) + rng.normal(0.0, 0.35)
    return horiz, vert, float(np.clip(temp_c, 24.0, 125.0))


def _init_sim_state() -> None:
    defaults = {
        "sim_running": False,
        "sim_step": 0,
        "sim_wear_pct": 5.0,
        "sim_shock": 0.0,
        "sim_history_feats": [],
        "sim_history_preds": [],
        "sim_last_waveforms": None,
        "sim_config_sig": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset_sim_history(wear_pct: float = 0.0) -> None:
    st.session_state["sim_step"] = 0
    st.session_state["sim_wear_pct"] = float(wear_pct)
    st.session_state["sim_shock"] = 0.0
    st.session_state["sim_history_feats"] = []
    st.session_state["sim_history_preds"] = []
    st.session_state["sim_last_waveforms"] = None


def _advance_simulation_step(
    predictor,
    rpm: float,
    load_n: float,
    condition_id: int,
    nominal_life_sec: float,
    fault_mode: str,
    wear_rate_mult: float,
    noise_level: float,
    n_steps: int = 1,
) -> None:
    """Advance physics twin by `n_steps` and run causal AI prognosis."""
    dt_sim_sec = max(30.0, nominal_life_sec / 80.0) * wear_rate_mult

    for _ in range(n_steps):
        step_idx = int(st.session_state["sim_step"])
        wear_pct = float(st.session_state["sim_wear_pct"])
        shock = float(st.session_state["sim_shock"])

        horiz, vert, temp_c = synthesize_bearing_snapshot(
            wear_fraction=wear_pct / 100.0,
            rpm=rpm,
            load_n=load_n,
            fault_mode=fault_mode,
            step_idx=step_idx,
            shock_boost=shock,
            noise_level=noise_level,
        )

        elapsed_sec = step_idx * dt_sim_sec
        feats = extract_snapshot_features(horiz, vert, rpm=rpm, load_n=load_n)
        feats["bearing_id"] = "SimDigitalTwin"
        feats["condition_id"] = condition_id
        feats["snapshot_idx"] = step_idx
        feats["elapsed_sec"] = elapsed_sec
        feats["temp_c"] = temp_c
        feats["sim_wear_pct"] = wear_pct
        feats["sim_true_hi_pct"] = max(0.0, 100.0 - wear_pct)

        st.session_state["sim_history_feats"].append(feats)
        # Keep causal sliding window bounded for snappy real-time rendering
        if len(st.session_state["sim_history_feats"]) > 160:
            st.session_state["sim_history_feats"] = st.session_state["sim_history_feats"][-160:]

        st.session_state["sim_last_waveforms"] = (horiz, vert, temp_c)
        st.session_state["sim_step"] = step_idx + 1

        # Progressive non-linear wear increment (accelerates as damage compounds)
        base_inc = 1.15 * wear_rate_mult
        accel = 1.0 + 1.6 * ((wear_pct / 100.0) ** 2)
        next_wear = min(100.0, wear_pct + base_inc * accel)
        st.session_state["sim_wear_pct"] = next_wear
        st.session_state["sim_shock"] = max(0.0, shock * 0.72)

    # Run causal AI inference over accumulated history
    df_hist = pd.DataFrame(st.session_state["sim_history_feats"])
    df_hist = add_causal_temporal_features(df_hist)
    pred_df = predictor.predict_feature_dataframe(df_hist)
    st.session_state["sim_history_preds"] = pred_df


def _plot_live_waveforms_and_spectrum(
    horiz: np.ndarray,
    vert: np.ndarray,
    rpm: float,
) -> go.Figure:
    """Create Plotly figure showing live 25.6 kHz waveform and Hilbert envelope FFT."""
    fs = ACC_SAMPLING_RATE_HZ
    n = horiz.size
    t_ms = (np.arange(n) / fs) * 1000.0

    # Envelope spectrum focused on 0 - 500 Hz where BPFO/BPFI/BSF/FTF harmonics reside
    h_clean = sanitize_signal(horiz)
    env = compute_envelope(h_clean, fs=fs)
    env_ac = env - np.mean(env)
    freqs = np.fft.rfftfreq(env_ac.size, d=1.0 / fs)
    mag = np.abs(np.fft.rfft(env_ac * np.hanning(env_ac.size))) / max(env_ac.size / 2.0, 1.0)
    mask = freqs <= 550.0

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Live Accelerometer Burst (25.6 kHz, 0.1s)",
            "Hilbert Envelope Spectrum & Fault Frequencies",
        ),
        horizontal_spacing=0.09,
    )

    fig.add_trace(
        go.Scatter(x=t_ms, y=horiz, name="Horiz Acc (g)", line=dict(color="#00D4FF", width=1.1)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=t_ms,
            y=vert,
            name="Vert Acc (g)",
            line=dict(color="#FFB84D", width=1.0),
            opacity=0.8,
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=freqs[mask],
            y=mag[mask],
            name="Envelope Amp",
            line=dict(color="#2EE59D", width=1.4),
            fill="tozeroy",
            fillcolor="rgba(46, 229, 157, 0.14)",
        ),
        row=1,
        col=2,
    )

    fault_freqs = bearing_fault_frequencies(rpm)
    markers = [
        ("FTF", fault_freqs["FTF"], "#A7B7CC"),
        ("BSF", fault_freqs["BSF"], "#FFB84D"),
        ("BPFO", fault_freqs["BPFO"], "#00D4FF"),
        ("BPFI", fault_freqs["BPFI"], "#FF4D6D"),
    ]
    for label, f_val, col in markers:
        if f_val <= 550.0:
            fig.add_vline(
                x=f_val,
                line_dash="dash",
                line_color=col,
                line_width=1.2,
                annotation_text=f"{label} ({f_val:.0f}Hz)",
                annotation_position="top",
                annotation_font_size=10,
                annotation_font_color=col,
                row=1,
                col=2,
            )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#131C2E",
        plot_bgcolor="#0E1626",
        height=310,
        margin=dict(l=35, r=20, t=38, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="right", x=1.0),
    )
    fig.update_xaxes(title_text="Time (ms)", row=1, col=1)
    fig.update_yaxes(title_text="Acceleration (g)", row=1, col=1)
    fig.update_xaxes(title_text="Frequency (Hz)", row=1, col=2)
    fig.update_yaxes(title_text="Envelope Mag", row=1, col=2)
    return fig


def _plot_live_prognosis_timeline(pred_df: pd.DataFrame) -> go.Figure:
    """Plot live AI Health Index % trajectory, uncertainty band, and RMS trend."""
    steps = pred_df["snapshot_idx"].to_numpy()
    pred_hi = pred_df["pred_hi_pct"].to_numpy()
    std_hi = pred_df["pred_std_pct"].to_numpy()
    rms = pred_df["hv_rms_combined"].to_numpy()

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=np.clip(pred_hi + std_hi, 0, 100),
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=np.clip(pred_hi - std_hi, 0, 100),
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(0, 212, 255, 0.16)",
            name="AI Uncertainty (±1σ)",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=pred_hi,
            mode="lines+markers",
            name="AI Health Index (%)",
            line=dict(color="#00D4FF", width=2.5),
            marker=dict(size=5),
        ),
        secondary_y=False,
    )

    if "sim_true_hi_pct" in pred_df.columns:
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=pred_df["sim_true_hi_pct"],
                mode="lines",
                name="Simulated True Life (%)",
                line=dict(color="#2EE59D", width=1.6, dash="dot"),
            ),
            secondary_y=False,
        )

    fig.add_trace(
        go.Scatter(
            x=steps,
            y=rms,
            mode="lines",
            name="Combined RMS (g)",
            line=dict(color="#FFB84D", width=1.8),
        ),
        secondary_y=True,
    )

    fig.add_hline(y=40, line_dash="dash", line_color="#FFB84D", line_width=1.0, secondary_y=False)
    fig.add_hline(y=15, line_dash="dash", line_color="#FF4D6D", line_width=1.0, secondary_y=False)

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#131C2E",
        plot_bgcolor="#0E1626",
        title="Real-Time AI Health Index Prognosis & Vibration Trend",
        height=320,
        margin=dict(l=40, r=40, t=44, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    fig.update_xaxes(title_text="Telemetry Cycle #")
    fig.update_yaxes(title_text="Health Index (%)", range=[-2, 105], secondary_y=False)
    fig.update_yaxes(title_text="Vibration RMS (g)", secondary_y=True)
    return fig


def render_simulation_workspace(predictor, data_root: Path) -> None:
    """Render the interactive Industrial Bearing Simulation & Digital Twin workspace."""
    _init_sim_state()

    st.markdown("### Live Industrial Bearing Digital Twin & AI Stream")
    st.caption(
        "Simulate mechanical bearing wear, inject raceway/ball faults, adjust load & RPM, "
        "and observe live 25.6 kHz signal processing and trained ML + PyTorch DL prognostics."
    )

    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns([1.3, 1.3, 1.1, 1.1])
    with ctrl_col1:
        preset_name = st.selectbox("Operating Regime", list(CONDITION_PRESETS.keys()), index=0)
        cond_id, preset_rpm, preset_load, nominal_life = CONDITION_PRESETS[preset_name]
    with ctrl_col2:
        fault_mode = st.selectbox("Fault Injection Mode", FAULT_MODES, index=0)
    with ctrl_col3:
        rpm = st.slider("Shaft Speed (RPM)", 1200, 2200, int(preset_rpm), step=50)
        load_n = st.slider("Radial Load (N)", 3000, 6000, int(preset_load), step=100)
    with ctrl_col4:
        wear_rate = st.slider("Wear Speed Multiplier", 0.5, 4.0, 1.5, step=0.25)
        noise_level = st.slider("Sensor Noise Scale", 0.5, 2.0, 1.0, step=0.1)

    # Interactive playback toolbar
    b1, b2, b3, b4, b5, b6 = st.columns([1.0, 1.0, 1.0, 1.2, 1.0, 1.8])
    with b1:
        if st.button(
            "⏸ Pause" if st.session_state["sim_running"] else "▶ Auto-Run",
            use_container_width=True,
            type="primary",
        ):
            st.session_state["sim_running"] = not st.session_state["sim_running"]
            st.rerun()
    with b2:
        if st.button("⏭ Step +1", use_container_width=True):
            st.session_state["sim_running"] = False
            _advance_simulation_step(
                predictor, rpm, load_n, cond_id, nominal_life, fault_mode, wear_rate, noise_level, n_steps=1
            )
    with b3:
        if st.button("⏩ Fast +5", use_container_width=True):
            st.session_state["sim_running"] = False
            _advance_simulation_step(
                predictor, rpm, load_n, cond_id, nominal_life, fault_mode, wear_rate, noise_level, n_steps=5
            )
    with b4:
        if st.button("⚡ Inject Spall Shock", use_container_width=True):
            st.session_state["sim_shock"] = min(0.85, float(st.session_state["sim_shock"]) + 0.35)
            st.session_state["sim_wear_pct"] = min(98.0, float(st.session_state["sim_wear_pct"]) + 12.0)
            _advance_simulation_step(
                predictor, rpm, load_n, cond_id, nominal_life, fault_mode, wear_rate, noise_level, n_steps=1
            )
    with b5:
        if st.button("↺ Reset", use_container_width=True):
            st.session_state["sim_running"] = False
            _reset_sim_history(wear_pct=4.0)
            _advance_simulation_step(
                predictor, rpm, load_n, cond_id, nominal_life, fault_mode, wear_rate, noise_level, n_steps=1
            )
            st.rerun()
    with b6:
        manual_wear = st.slider(
            "Scrub Bearing Wear (%)",
            min_value=0,
            max_value=99,
            value=int(round(st.session_state["sim_wear_pct"])),
            help="Jump directly to any lifecycle wear stage and evaluate the trained AI models.",
        )
        if abs(manual_wear - round(st.session_state["sim_wear_pct"])) >= 3 and not st.session_state["sim_running"]:
            st.session_state["sim_wear_pct"] = float(manual_wear)
            _advance_simulation_step(
                predictor, rpm, load_n, cond_id, nominal_life, fault_mode, wear_rate, noise_level, n_steps=1
            )

    # Ensure at least one initial snapshot exists
    if not st.session_state["sim_history_feats"]:
        _advance_simulation_step(
            predictor, rpm, load_n, cond_id, nominal_life, fault_mode, wear_rate, noise_level, n_steps=1
        )
    elif st.session_state["sim_running"]:
        if st.session_state["sim_wear_pct"] >= 99.5:
            st.session_state["sim_running"] = False
        else:
            _advance_simulation_step(
                predictor, rpm, load_n, cond_id, nominal_life, fault_mode, wear_rate, noise_level, n_steps=1
            )

    pred_df: pd.DataFrame = st.session_state["sim_history_preds"]
    latest = pred_df.iloc[-1]
    horiz, vert, temp_c = st.session_state["sim_last_waveforms"]

    pred_hi = float(latest["pred_hi_pct"])
    pred_std = float(latest["pred_std_pct"])
    pred_rul_min = float(latest["pred_rul_min"])
    stage_id = int(latest["pred_stage"])
    stage_label = str(latest["pred_stage_label"])
    rms_g = float(latest["hv_rms_combined"])
    kurt_val = float(max(latest["h_kurtosis"], latest["v_kurtosis"]))

    # Top KPI strip
    k1, k2, k3, k4, k5 = st.columns(5)
    stage_accent = {0: "#2EE59D", 1: "#00D4FF", 2: "#FFB84D", 3: "#FF4D6D"}[stage_id]
    with k1:
        render_kpi_card("AI Health Index", f"{pred_hi:.1f}%", f"±{pred_std:.1f}% model spread", accent=stage_accent)
    with k2:
        render_kpi_card("Predicted RUL", f"{pred_rul_min:.1f} min", f"{float(latest['pred_rul_sec']):.0f} sec remaining", accent="#00D4FF")
    with k3:
        render_kpi_card("Combined RMS", f"{rms_g:.3f} g", f"H: {float(latest['h_rms']):.2f}g · V: {float(latest['v_rms']):.2f}g", accent="#FFB84D")
    with k4:
        render_kpi_card("Peak Kurtosis", f"{kurt_val:.2f}", f"Crest: {float(latest['h_crest']):.2f}", accent="#A78BFA")
    with k5:
        render_kpi_card("Bearing Temp", f"{temp_c:.1f} °C", f"Cycle #{int(latest['snapshot_idx']) + 1}", accent="#FF6B6B" if temp_c > 70 else "#2EE59D")

    st.markdown("<div style='height: 0.55rem'></div>", unsafe_allow_html=True)

    # Twin Canvas + Live Prognosis Curve
    left_col, right_col = st.columns([1.05, 1.35])
    with left_col:
        render_bearing_digital_twin(
            rpm=rpm,
            load_n=load_n,
            health_index_pct=pred_hi,
            predicted_rul_min=pred_rul_min,
            rms_g=rms_g,
            kurtosis_val=kurt_val,
            temp_c=temp_c,
            stage_id=stage_id,
            stage_label=stage_label,
            fault_mode=fault_mode,
            is_running=True,
            height=410,
        )
        render_stage_advisory(stage_id, fault_hint=fault_mode)

    with right_col:
        st.plotly_chart(_plot_live_prognosis_timeline(pred_df), use_container_width=True)

        # Model-by-model consensus table
        model_cols = {
            "HistGBR": "pred_hi_hist_gbr",
            "Random Forest": "pred_hi_random_forest",
            "Extra Trees": "pred_hi_extra_trees",
            "PyTorch CNN+GRU": "pred_hi_temporal_cnn_gru",
            "PyTorch ResMLP": "pred_hi_res_mlp",
        }
        consensus_rows = []
        for label, col in model_cols.items():
            if col in pred_df.columns:
                consensus_rows.append({"Model": label, "Predicted Health %": round(float(latest[col]) * 100.0, 2)})
        if consensus_rows:
            c_df = pd.DataFrame(consensus_rows)
            fig_bar = go.Figure(
                go.Bar(
                    x=c_df["Predicted Health %"],
                    y=c_df["Model"],
                    orientation="h",
                    marker_color=["#00D4FF", "#2EE59D", "#38BDF8", "#A78BFA", "#FFB84D"][: len(c_df)],
                    text=[f"{v:.1f}%" for v in c_df["Predicted Health %"]],
                    textposition="auto",
                )
            )
            fig_bar.update_layout(
                template="plotly_dark",
                paper_bgcolor="#131C2E",
                plot_bgcolor="#0E1626",
                title="Live Multi-Model Consensus (ML + PyTorch DL)",
                xaxis=dict(range=[0, 105], title="Health Index (%)"),
                height=195,
                margin=dict(l=20, r=20, t=34, b=24),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    # Full-width Live Signal & Envelope Spectrum
    st.plotly_chart(_plot_live_waveforms_and_spectrum(horiz, vert, rpm), use_container_width=True)

    # Auto-run step scheduling
    if st.session_state["sim_running"]:
        time.sleep(0.55)
        st.rerun()
