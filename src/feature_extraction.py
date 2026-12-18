"""Domain-informed vibration feature extraction for bearing prognostics.

Extracts time-domain, frequency-domain (FFT), Hilbert envelope, cross-axis,
and causal degradation-progression features from PRONOSTIA vibration snapshots.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.data_loader import (
    ACC_SAMPLING_RATE_HZ,
    BearingMetadata,
    SNAPSHOT_INTERVAL_SEC,
    assign_degradation_stage,
    bearing_fault_frequencies,
    load_bearing_snapshots,
)
from src.preprocessing import compute_envelope, exponential_moving_average, preprocess_pair

FREQ_BANDS_HZ: Tuple[Tuple[str, float, float], ...] = (
    ("b0_1k", 20.0, 1000.0),
    ("b1_3k", 1000.0, 3000.0),
    ("b3_5k", 3000.0, 5000.0),
    ("b5_8k", 5000.0, 8000.0),
    ("b8_10k", 8000.0, 10000.0),
    ("b10_12k", 10000.0, 12800.0),
)

TIME_FEATURES_PER_AXIS = (
    "rms",
    "peak",
    "p2p",
    "mav",
    "std",
    "var",
    "skew",
    "kurtosis",
    "crest",
    "impulse",
    "shape",
    "clearance",
    "zcr",
    "energy",
)


@lru_cache(maxsize=16)
def _cached_window_and_freqs(n: int, fs: float) -> Tuple[np.ndarray, float, np.ndarray]:
    window = np.hanning(n)
    norm_factor = float(np.sum(window) * 0.5 + 1e-12)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    return window, norm_factor, freqs


def _fast_skew_kurtosis(x: np.ndarray, std: float) -> Tuple[float, float]:
    """Vectorized skewness and excess kurtosis (Fisher)."""
    if x.size <= 4 or std <= 1e-12:
        return 0.0, 0.0
    z = (x - np.mean(x)) / std
    z2 = z * z
    sk = float(np.mean(z2 * z))
    ku = float(np.mean(z2 * z2) - 3.0)
    return sk, ku


def _extract_axis_time_features(x: np.ndarray, prefix: str) -> Dict[str, float]:
    """Compute statistical and impulsive time-domain features for one axis."""
    eps = 1e-12
    abs_x = np.abs(x)
    rms = float(np.sqrt(np.mean(x * x)) + eps)
    peak = float(np.max(abs_x))
    p2p = float(np.max(x) - np.min(x))
    mav = float(np.mean(abs_x) + eps)
    std = float(np.std(x))
    var = std * std
    sk, ku = _fast_skew_kurtosis(x, std)
    crest = float(peak / rms)
    impulse = float(peak / mav)
    shape = float(rms / mav)
    sqrt_mean = float((np.mean(np.sqrt(abs_x)) ** 2) + eps)
    clearance = float(peak / sqrt_mean)
    zcr = float(np.mean(np.abs(np.diff(np.signbit(x))))) if x.size > 1 else 0.0
    energy = float(np.sum(x * x) / max(x.size, 1))

    return {
        f"{prefix}_rms": rms,
        f"{prefix}_peak": peak,
        f"{prefix}_p2p": p2p,
        f"{prefix}_mav": mav,
        f"{prefix}_std": std,
        f"{prefix}_var": var,
        f"{prefix}_skew": sk,
        f"{prefix}_kurtosis": ku,
        f"{prefix}_crest": crest,
        f"{prefix}_impulse": impulse,
        f"{prefix}_shape": shape,
        f"{prefix}_clearance": clearance,
        f"{prefix}_zcr": zcr,
        f"{prefix}_energy": energy,
    }


def _extract_axis_freq_features(
    x: np.ndarray,
    prefix: str,
    fs: float = ACC_SAMPLING_RATE_HZ,
    rpm: float = 1800.0,
) -> Dict[str, float]:
    """Compute FFT spectral moments, entropy, band energy ratios, and envelope stats."""
    eps = 1e-12
    n = x.size
    window, norm_factor, freqs = _cached_window_and_freqs(n, fs)
    xw = x * window
    mag = np.abs(np.fft.rfft(xw)) / norm_factor
    psd = mag * mag
    total_power = float(np.sum(psd) + eps)
    probs = psd / total_power

    centroid = float(np.sum(freqs * probs))
    spread = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * probs)))
    spec_skew = (
        float(np.sum((((freqs - centroid) / (spread + eps)) ** 3) * probs))
        if spread > eps
        else 0.0
    )
    spec_kurt = (
        float(np.sum((((freqs - centroid) / (spread + eps)) ** 4) * probs))
        if spread > eps
        else 0.0
    )
    spec_entropy = float(-np.sum(probs * np.log2(probs + eps)) / np.log2(max(probs.size, 2)))
    peak_idx = int(np.argmax(mag))
    peak_freq = float(freqs[peak_idx])
    peak_mag = float(mag[peak_idx])

    feats: Dict[str, float] = {
        f"{prefix}_spec_centroid": centroid,
        f"{prefix}_spec_spread": spread,
        f"{prefix}_spec_skew": spec_skew,
        f"{prefix}_spec_kurtosis": spec_kurt,
        f"{prefix}_spec_entropy": spec_entropy,
        f"{prefix}_spec_peak_freq": peak_freq,
        f"{prefix}_spec_peak_mag": peak_mag,
        f"{prefix}_spec_total_power": total_power,
    }

    for band_name, f_low, f_high in FREQ_BANDS_HZ:
        mask = (freqs >= f_low) & (freqs < f_high)
        band_power = float(np.sum(psd[mask])) if np.any(mask) else 0.0
        feats[f"{prefix}_band_{band_name}_ratio"] = float(band_power / total_power)

    # Hilbert envelope statistics & bearing fault frequency band energies
    env = compute_envelope(x, fs=fs)
    env_ac = env - np.mean(env)
    env_rms = float(np.sqrt(np.mean(env * env)) + eps)
    env_peak = float(np.max(env))
    _, env_kurt = _fast_skew_kurtosis(env_ac, float(np.std(env_ac)))
    feats[f"{prefix}_env_rms"] = env_rms
    feats[f"{prefix}_env_peak"] = env_peak
    feats[f"{prefix}_env_kurtosis"] = env_kurt

    env_win, _, env_freqs = _cached_window_and_freqs(env_ac.size, fs)
    env_mag = np.abs(np.fft.rfft(env_ac * env_win))
    env_psd = env_mag * env_mag
    env_total = float(np.sum(env_psd) + eps)

    fault_freqs = bearing_fault_frequencies(rpm)
    for key in ("BPFO", "BPFI", "BSF", "FTF"):
        f0 = fault_freqs[key]
        # Sum fundamental + 2nd + 3rd harmonics within +-12 Hz tolerance
        harm_energy = 0.0
        for h_mult in (1.0, 2.0, 3.0):
            fh = f0 * h_mult
            h_mask = (env_freqs >= max(1.0, fh - 12.0)) & (env_freqs <= fh + 12.0)
            if np.any(h_mask):
                harm_energy += float(np.sum(env_psd[h_mask]))
        feats[f"{prefix}_env_{key}_ratio"] = float(harm_energy / env_total)

    return feats


def extract_snapshot_features(
    horiz_acc: np.ndarray,
    vert_acc: np.ndarray,
    rpm: float = 1800.0,
    load_n: float = 4000.0,
    fs: float = ACC_SAMPLING_RATE_HZ,
    apply_bandpass: bool = True,
) -> Dict[str, float]:
    """Extract full feature vector from a single (horiz_acc, vert_acc) snapshot."""
    h_clean, v_clean = preprocess_pair(horiz_acc, vert_acc, fs=fs, apply_bandpass=apply_bandpass)

    feats: Dict[str, float] = {
        "rpm": float(rpm),
        "load_n": float(load_n),
    }
    feats.update(_extract_axis_time_features(h_clean, "h"))
    feats.update(_extract_axis_time_features(v_clean, "v"))
    feats.update(_extract_axis_freq_features(h_clean, "h", fs=fs, rpm=rpm))
    feats.update(_extract_axis_freq_features(v_clean, "v", fs=fs, rpm=rpm))

    # Cross-axis fusion features
    eps = 1e-12
    feats["hv_rms_combined"] = float(np.sqrt(feats["h_rms"] ** 2 + feats["v_rms"] ** 2))
    feats["hv_rms_ratio"] = float(feats["h_rms"] / (feats["v_rms"] + eps))
    feats["hv_peak_max"] = float(max(feats["h_peak"], feats["v_peak"]))
    feats["hv_kurtosis_max"] = float(max(feats["h_kurtosis"], feats["v_kurtosis"]))
    feats["hv_energy_total"] = float(feats["h_energy"] + feats["v_energy"])
    if h_clean.size == v_clean.size and h_clean.size > 2:
        std_h = np.std(h_clean)
        std_v = np.std(v_clean)
        if std_h > eps and std_v > eps:
            corr = float(np.corrcoef(h_clean, v_clean)[0, 1])
            feats["hv_corr"] = corr if np.isfinite(corr) else 0.0
        else:
            feats["hv_corr"] = 0.0
    else:
        feats["hv_corr"] = 0.0

    return feats


def add_causal_temporal_features(
    df: pd.DataFrame,
    baseline_window: int = 20,
) -> pd.DataFrame:
    """Add strictly causal baseline-normalized and trend features per bearing.

    Uses only snapshots [0..t] at timestep t (zero future data leakage).
    """
    out = df.copy()
    groups = out.groupby("bearing_id", sort=False) if "bearing_id" in out.columns else [(None, out)]

    enriched_frames: List[pd.DataFrame] = []
    for _, g in groups:
        g = g.sort_values("snapshot_idx").copy() if "snapshot_idx" in g.columns else g.copy()
        n = len(g)
        base_n = min(baseline_window, max(1, n))

        # Running healthy baseline from initial snapshots only (causal at early steps)
        for col in ("h_rms", "v_rms", "hv_rms_combined", "h_env_rms", "v_env_rms", "h_kurtosis", "v_kurtosis"):
            vals = g[col].to_numpy(dtype=np.float64)
            # At step i < base_n use median of [0..i]; for i >= base_n lock healthy baseline [0..base_n]
            baseline_vals = np.empty(n, dtype=np.float64)
            locked_base = float(np.median(vals[:base_n]))
            for i in range(n):
                if i < base_n:
                    baseline_vals[i] = float(np.median(vals[: i + 1]))
                else:
                    baseline_vals[i] = locked_base
            eps = 1e-9 if "kurtosis" not in col else 1.0
            if "kurtosis" in col:
                g[f"{col}_delta_base"] = vals - baseline_vals
            else:
                g[f"{col}_ratio_base"] = vals / np.maximum(np.abs(baseline_vals), eps)

        # Causal exponential moving averages and cumulative maxima
        for col in ("hv_rms_combined", "h_rms", "v_rms", "h_env_rms", "hv_kurtosis_max"):
            vals = g[col].to_numpy(dtype=np.float64)
            ema_fast = exponential_moving_average(vals, alpha=0.25)
            ema_slow = exponential_moving_average(vals, alpha=0.06)
            g[f"{col}_ema_fast"] = ema_fast
            g[f"{col}_ema_slow"] = ema_slow
            g[f"{col}_ema_ratio"] = ema_fast / np.maximum(np.abs(ema_slow), 1e-9)
            g[f"{col}_cummax"] = np.maximum.accumulate(vals)
            # First-order smoothed rate of change
            diff = np.zeros_like(ema_fast)
            if n > 1:
                diff[1:] = np.diff(ema_fast)
            g[f"{col}_slope"] = diff

        # Elapsed time & causal cumulative energy exposure
        if "elapsed_sec" in g.columns:
            elapsed = g["elapsed_sec"].to_numpy(dtype=np.float64)
        else:
            elapsed = np.arange(n, dtype=np.float64) * SNAPSHOT_INTERVAL_SEC
            g["elapsed_sec"] = elapsed

        g["elapsed_hours"] = elapsed / 3600.0
        g["cum_rms_exposure"] = np.cumsum(g["hv_rms_combined"].to_numpy(dtype=np.float64)) * SNAPSHOT_INTERVAL_SEC
        g["log_cum_energy"] = np.log1p(
            np.cumsum(g["hv_energy_total"].to_numpy(dtype=np.float64))
        )
        enriched_frames.append(g)

    result = pd.concat(enriched_frames, axis=0).reset_index(drop=True)
    return result


def _extract_single_bearing(meta: BearingMetadata) -> List[Dict[str, float | int | str]]:
    """Extract all snapshot feature dictionaries for one PRONOSTIA bearing."""
    snapshots = load_bearing_snapshots(meta, include_temperature=False)
    total_life = meta.total_life_sec if meta.total_life_sec > 0 else 1.0
    rows: List[Dict[str, float | int | str]] = []
    for snap_idx, elapsed_sec, horiz, vert, temp_c in snapshots:
        feats = extract_snapshot_features(
            horiz,
            vert,
            rpm=meta.rpm,
            load_n=meta.load_n,
        )
        rul_sec = max(0.0, meta.total_life_sec - elapsed_sec)
        rul_pct = float(100.0 * rul_sec / total_life)
        stage = assign_degradation_stage(rul_pct)

        feats["bearing_id"] = meta.bearing_id
        feats["split_set"] = meta.split_set
        feats["condition_id"] = meta.condition_id
        feats["snapshot_idx"] = snap_idx
        feats["elapsed_sec"] = elapsed_sec
        feats["total_life_sec"] = meta.total_life_sec
        feats["rul_sec"] = rul_sec
        feats["rul_pct"] = rul_pct
        feats["health_index"] = rul_pct / 100.0
        feats["degradation_stage"] = stage
        feats["temp_c"] = float(temp_c) if temp_c is not None else np.nan
        rows.append(feats)
    return rows


def build_bearing_feature_dataframe(
    bearings: Sequence[BearingMetadata],
    verbose: bool = True,
    max_workers: Optional[int] = None,
) -> pd.DataFrame:
    """Extract features across a list of PRONOSTIA bearings in parallel and attach targets."""
    workers = max_workers or min(len(bearings), max(2, os.cpu_count() or 2))
    all_rows: List[Dict[str, float | int | str]] = []

    if workers > 1 and len(bearings) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for meta, b_rows in zip(bearings, pool.map(_extract_single_bearing, bearings)):
                if verbose:
                    print(
                        f"  Extracted: {meta.bearing_id} ({meta.split_set}, "
                        f"{meta.n_snapshots} snapshots, {int(meta.rpm)} RPM / {int(meta.load_n)} N)"
                    )
                all_rows.extend(b_rows)
    else:
        for meta in bearings:
            b_rows = _extract_single_bearing(meta)
            if verbose:
                print(
                    f"  Extracted: {meta.bearing_id} ({meta.split_set}, "
                    f"{meta.n_snapshots} snapshots, {int(meta.rpm)} RPM / {int(meta.load_n)} N)"
                )
            all_rows.extend(b_rows)

    df = pd.DataFrame(all_rows)
    df = add_causal_temporal_features(df)
    return df


METADATA_AND_TARGET_COLS = {
    "bearing_id",
    "split_set",
    "condition_id",
    "snapshot_idx",
    "elapsed_sec",
    "total_life_sec",
    "rul_sec",
    "rul_pct",
    "health_index",
    "degradation_stage",
    "temp_c",
}


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """Return ordered list of numeric model input feature column names."""
    return [c for c in df.columns if c not in METADATA_AND_TARGET_COLS]
