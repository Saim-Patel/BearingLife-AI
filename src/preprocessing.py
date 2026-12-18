"""Signal preprocessing utilities for bearing vibration trajectories."""

from __future__ import annotations

from functools import lru_cache
from typing import Tuple

import numpy as np
from scipy.signal import butter, filtfilt, hilbert


@lru_cache(maxsize=32)
def _butter_bandpass_coeffs(fs: float, lowcut_hz: float, highcut_hz: float, order: int) -> Tuple[np.ndarray, np.ndarray]:
    nyq = 0.5 * fs
    low = max(lowcut_hz / nyq, 1e-4)
    high = min(highcut_hz / nyq, 0.99)
    return butter(order, [low, high], btype="band")


@lru_cache(maxsize=32)
def _butter_highpass_coeffs(fs: float, cutoff_hz: float, order: int) -> Tuple[np.ndarray, np.ndarray]:
    nyq = 0.5 * fs
    norm_cutoff = min(max(cutoff_hz / nyq, 1e-4), 0.99)
    return butter(order, norm_cutoff, btype="high")


def sanitize_signal(signal: np.ndarray, clip_sigma: float = 10.0) -> np.ndarray:
    """Replace non-finite samples, remove DC offset, and suppress extreme spikes."""
    arr = np.asarray(signal, dtype=np.float64).copy()
    if arr.size == 0:
        return arr

    finite_mask = np.isfinite(arr)
    if not np.all(finite_mask):
        if np.any(finite_mask):
            fill_val = float(np.median(arr[finite_mask]))
            arr[~finite_mask] = fill_val
        else:
            return np.zeros_like(arr)

    arr = arr - np.mean(arr)

    if clip_sigma > 0 and arr.size > 16:
        mad = float(np.median(np.abs(arr - np.median(arr))))
        robust_std = 1.4826 * mad
        if robust_std > 1e-9:
            limit = clip_sigma * robust_std
            arr = np.clip(arr, -limit, limit)
    return arr


def bandpass_filter(
    signal: np.ndarray,
    fs: float = 25_600.0,
    lowcut_hz: float = 20.0,
    highcut_hz: float = 12_000.0,
    order: int = 4,
) -> np.ndarray:
    """Apply zero-phase Butterworth bandpass filter to vibration signal."""
    arr = np.asarray(signal, dtype=np.float64)
    if arr.size < 32:
        return arr

    nyq = 0.5 * fs
    low = max(lowcut_hz / nyq, 1e-4)
    high = min(highcut_hz / nyq, 0.99)
    if low >= high:
        return arr

    b, a = _butter_bandpass_coeffs(fs, lowcut_hz, highcut_hz, order)
    return filtfilt(b, a, arr)


def highpass_filter(
    signal: np.ndarray,
    fs: float = 25_600.0,
    cutoff_hz: float = 1_500.0,
    order: int = 4,
) -> np.ndarray:
    """Isolate high-frequency bearing structural resonance bands for envelope analysis."""
    arr = np.asarray(signal, dtype=np.float64)
    if arr.size < 32:
        return arr

    b, a = _butter_highpass_coeffs(fs, cutoff_hz, order)
    return filtfilt(b, a, arr)


def compute_envelope(signal: np.ndarray, fs: float = 25_600.0) -> np.ndarray:
    """Compute Hilbert envelope of high-pass filtered bearing resonance signal."""
    filtered = highpass_filter(signal, fs=fs, cutoff_hz=1_500.0)
    analytic = hilbert(filtered)
    return np.abs(analytic)


def preprocess_pair(
    horiz_acc: np.ndarray,
    vert_acc: np.ndarray,
    fs: float = 25_600.0,
    apply_bandpass: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Clean and optionally bandpass-filter horizontal and vertical vibration signals."""
    h_clean = sanitize_signal(horiz_acc)
    v_clean = sanitize_signal(vert_acc)
    if apply_bandpass:
        h_clean = bandpass_filter(h_clean, fs=fs)
        v_clean = bandpass_filter(v_clean, fs=fs)
    return h_clean, v_clean


def exponential_moving_average(values: np.ndarray, alpha: float = 0.2) -> np.ndarray:
    """Causal exponential moving average (no future look-ahead)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr
    out = np.empty_like(arr)
    out[0] = arr[0]
    for i in range(1, arr.size):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out
