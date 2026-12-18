"""Unit and integration tests for BearingLife AI signal, feature, and inference pipelines."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.simulation import synthesize_bearing_snapshot
from src.data_loader import (
    ACC_SAMPLING_RATE_HZ,
    ACC_SAMPLES_PER_FILE,
    assign_degradation_stage,
    bearing_fault_frequencies,
    parse_bearing_condition,
)
from src.evaluate import phm2012_score_single
from src.feature_extraction import add_causal_temporal_features, extract_snapshot_features
from src.model import build_sequence_windows
from src.prediction import BearingLifePredictor
from src.preprocessing import compute_envelope, preprocess_pair, sanitize_signal


def test_bearing_condition_and_fault_frequencies() -> None:
    c1 = parse_bearing_condition("Bearing1_3")
    c2 = parse_bearing_condition("Bearing2_5")
    c3 = parse_bearing_condition("Bearing3_2")
    assert c1["rpm"] == 1800.0 and c1["load_n"] == 4000.0
    assert c2["rpm"] == 1650.0 and c2["load_n"] == 4200.0
    assert c3["rpm"] == 1500.0 and c3["load_n"] == 5000.0

    freqs = bearing_fault_frequencies(1800.0)
    assert np.isclose(freqs["fr"], 30.0)
    assert freqs["BPFI"] > freqs["BPFO"] > freqs["BSF"] > freqs["FTF"] > 0.0


def test_signal_sanitization_and_preprocessing() -> None:
    raw = np.array([1.0, np.nan, np.inf, -np.inf, 2.0, 3.0] * 100, dtype=np.float64)
    clean = sanitize_signal(raw)
    assert clean.shape == raw.shape
    assert np.all(np.isfinite(clean))
    assert abs(np.mean(clean)) < 1e-6

    h_raw, v_raw, _ = synthesize_bearing_snapshot(0.3, 1800.0, 4000.0, "Natural Multi-Mode Wear", step_idx=5)
    h_p, v_p = preprocess_pair(h_raw, v_raw, fs=ACC_SAMPLING_RATE_HZ)
    assert h_p.shape == (ACC_SAMPLES_PER_FILE,)
    assert v_p.shape == (ACC_SAMPLES_PER_FILE,)
    env = compute_envelope(h_p, fs=ACC_SAMPLING_RATE_HZ)
    assert env.shape == h_p.shape
    assert np.all(env >= 0.0)


def test_feature_extraction_and_causality() -> None:
    rows = []
    for i in range(10):
        h, v, _ = synthesize_bearing_snapshot(i * 0.08, 1800.0, 4000.0, "Outer Race Spall (BPFO)", step_idx=i)
        feats = extract_snapshot_features(h, v, rpm=1800.0, load_n=4000.0)
        feats["bearing_id"] = "TestBearing"
        feats["snapshot_idx"] = i
        feats["elapsed_sec"] = i * 10.0
        rows.append(feats)

    df_full = add_causal_temporal_features(pd.DataFrame(rows))
    df_prefix = add_causal_temporal_features(pd.DataFrame(rows[:5]))

    # Strictly causal: adding future timesteps must NOT alter timestep 4 features!
    for col in ("h_rms_ratio_base", "hv_rms_combined_ema_fast", "hv_rms_combined_slope", "cum_rms_exposure"):
        assert np.isclose(df_full.loc[4, col], df_prefix.loc[4, col], atol=1e-9)

    assert df_full.loc[9, "hv_rms_combined"] > df_full.loc[0, "hv_rms_combined"]


def test_sequence_window_causality_and_phm_scoring() -> None:
    X = np.arange(20 * 3, dtype=np.float32).reshape(20, 3)
    groups = np.array(["B1"] * 12 + ["B2"] * 8)
    win = build_sequence_windows(X, groups, seq_len=5)
    assert win.shape == (20, 5, 3)
    # First timestep of B2 must only contain B2's first row edge-padded, never B1 rows
    assert np.allclose(win[12], np.repeat(X[12:13], 5, axis=0))

    err_exact, score_exact = phm2012_score_single(1000.0, 1000.0)
    assert err_exact == 0.0 and np.isclose(score_exact, 1.0)

    err_early, score_early = phm2012_score_single(1000.0, 800.0)  # +20% early -> score 0.5
    assert np.isclose(err_early, 20.0) and np.isclose(score_early, 0.5)

    err_late, score_late = phm2012_score_single(1000.0, 1100.0)  # -10% late -> score 0.25
    assert np.isclose(err_late, -10.0) and np.isclose(score_late, 0.25)


def test_stage_mapping() -> None:
    assert assign_degradation_stage(85.0) == 0
    assert assign_degradation_stage(55.0) == 1
    assert assign_degradation_stage(25.0) == 2
    assert assign_degradation_stage(5.0) == 3


def test_trained_artifacts_inference_if_present() -> None:
    artifacts_dir = PROJECT_ROOT / "models" / "model_artifacts"
    if not (artifacts_dir / "metadata.json").exists():
        pytest.skip("Model artifacts not trained yet.")

    predictor = BearingLifePredictor(artifacts_dir)
    history = []
    for idx, wear in enumerate([0.05, 0.35, 0.80]):
        h, v, _ = synthesize_bearing_snapshot(wear, 1800.0, 4000.0, "Natural Multi-Mode Wear", step_idx=idx)
        history.append((h, v, idx * 600.0))

    res_early = predictor.predict_online_snapshot(history[:1], rpm=1800.0, load_n=4000.0)
    res_late = predictor.predict_online_snapshot(history, rpm=1800.0, load_n=4000.0)

    assert 0.0 <= res_early.health_index_pct <= 100.0
    assert 0.0 <= res_late.health_index_pct <= 100.0
    assert res_early.predicted_rul_sec >= 0.0
    assert res_late.health_index_pct <= res_early.health_index_pct + 5.0
