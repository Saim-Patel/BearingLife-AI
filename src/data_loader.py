"""PRONOSTIA (IEEE PHM 2012) bearing dataset loader and metadata utilities.

Handles both comma-separated and semicolon-separated accelerometer CSV files
from the PRONOSTIA experimental testbed across all three operating conditions.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# PRONOSTIA sampling parameters (IEEE PHM 2012 Data Challenge specification)
ACC_SAMPLING_RATE_HZ: int = 25_600
ACC_SAMPLES_PER_FILE: int = 2_560
SNAPSHOT_INTERVAL_SEC: float = 10.0

# Bearing geometry parameters (NSK 6804DD / PRONOSTIA testbed)
BEARING_GEOMETRY: Dict[str, float] = {
    "n_balls": 13,
    "ball_diameter_mm": 3.5,
    "pitch_diameter_mm": 25.6,
    "contact_angle_deg": 0.0,
}

# Operating conditions defined by the IEEE PHM 2012 benchmark
OPERATING_CONDITIONS: Dict[int, Dict[str, float | str]] = {
    1: {"condition_id": 1, "rpm": 1800.0, "load_n": 4000.0, "label": "1800 RPM / 4000 N"},
    2: {"condition_id": 2, "rpm": 1650.0, "load_n": 4200.0, "label": "1650 RPM / 4200 N"},
    3: {"condition_id": 3, "rpm": 1500.0, "load_n": 5000.0, "label": "1500 RPM / 5000 N"},
}

BEARING_PATTERN = re.compile(r"Bearing(\d+)_(\d+)$")
ACC_FILE_PATTERN = re.compile(r"acc_(\d+)\.csv$")
TEMP_FILE_PATTERN = re.compile(r"temp_(\d+)\.csv$")


@dataclass(frozen=True)
class BearingMetadata:
    """Metadata describing a single PRONOSTIA run-to-failure bearing."""

    bearing_id: str
    split_set: str
    condition_id: int
    rpm: float
    load_n: float
    n_snapshots: int
    total_life_sec: float
    path: Path


def parse_bearing_condition(bearing_id: str) -> Dict[str, float | str]:
    """Infer operating condition (RPM and radial load) from bearing ID."""
    match = BEARING_PATTERN.search(bearing_id)
    if not match:
        return OPERATING_CONDITIONS[1]
    cond_id = int(match.group(1))
    return OPERATING_CONDITIONS.get(cond_id, OPERATING_CONDITIONS[1])


def bearing_fault_frequencies(rpm: float) -> Dict[str, float]:
    """Compute theoretical bearing characteristic defect frequencies (Hz).

    Returns shaft rotation frequency (fr), outer race (BPFO), inner race (BPFI),
    ball spin (BSF), and fundamental train/cage (FTF) frequencies.
    """
    fr = rpm / 60.0
    n = BEARING_GEOMETRY["n_balls"]
    d = BEARING_GEOMETRY["ball_diameter_mm"]
    big_d = BEARING_GEOMETRY["pitch_diameter_mm"]
    cos_a = np.cos(np.deg2rad(BEARING_GEOMETRY["contact_angle_deg"]))
    ratio = (d / big_d) * cos_a

    return {
        "fr": float(fr),
        "BPFO": float(0.5 * n * fr * (1.0 - ratio)),
        "BPFI": float(0.5 * n * fr * (1.0 + ratio)),
        "BSF": float((big_d / (2.0 * d)) * fr * (1.0 - ratio**2)),
        "FTF": float(0.5 * fr * (1.0 - ratio)),
    }


def _detect_delimiter(file_path: Path) -> str:
    """Detect whether an accelerometer/temperature CSV uses ',' or ';'."""
    with open(file_path, "r", encoding="utf-8", errors="ignore") as handle:
        first_line = handle.readline()
    if ";" in first_line and "," not in first_line:
        return ";"
    return ","


def read_accelerometer_csv(file_path: Path | str) -> Tuple[np.ndarray, np.ndarray]:
    """Read one PRONOSTIA `acc_XXXXX.csv` snapshot into (horiz_acc, vert_acc)."""
    path = Path(file_path)
    sep = _detect_delimiter(path)
    arr = np.loadtxt(path, delimiter=sep, usecols=(4, 5), dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, 2)
    return arr[:, 0], arr[:, 1]


def read_temperature_csv(file_path: Path | str) -> Optional[float]:
    """Read one PRONOSTIA `temp_XXXXX.csv` snapshot and return its mean temperature (C)."""
    path = Path(file_path)
    if not path.exists():
        return None
    sep = _detect_delimiter(path)
    try:
        arr = np.loadtxt(path, delimiter=sep, usecols=(4,), dtype=np.float64)
        if arr.size == 0:
            return None
        return float(np.mean(arr))
    except Exception as exc:  # pragma: no cover - defensive fallback
        logger.warning("Failed reading temperature file %s: %s", path, exc)
        return None


def _sorted_snapshot_files(bearing_dir: Path, prefix: str) -> List[Path]:
    """Return sorted snapshot CSV paths (`acc_*.csv` or `temp_*.csv`)."""
    pattern = ACC_FILE_PATTERN if prefix == "acc" else TEMP_FILE_PATTERN
    files = []
    for item in bearing_dir.iterdir():
        if item.is_file():
            m = pattern.match(item.name)
            if m:
                files.append((int(m.group(1)), item))
    files.sort(key=lambda pair: pair[0])
    return [pair[1] for pair in files]


def discover_pronostia_bearings(
    dataset_root: Path | str,
    subsets: Iterable[str] = ("Learning_set", "Full_Test_Set"),
) -> List[BearingMetadata]:
    """Discover all valid bearing directories under the PRONOSTIA root."""
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"PRONOSTIA dataset directory not found: {root}")

    discovered: List[BearingMetadata] = []
    for subset in subsets:
        subset_dir = root / subset
        if not subset_dir.exists():
            continue
        for bearing_dir in sorted(subset_dir.iterdir()):
            if not bearing_dir.is_dir():
                continue
            if not BEARING_PATTERN.match(bearing_dir.name):
                continue
            acc_files = _sorted_snapshot_files(bearing_dir, "acc")
            if not acc_files:
                continue
            cond = parse_bearing_condition(bearing_dir.name)
            n_snap = len(acc_files)
            discovered.append(
                BearingMetadata(
                    bearing_id=bearing_dir.name,
                    split_set=subset,
                    condition_id=int(cond["condition_id"]),
                    rpm=float(cond["rpm"]),
                    load_n=float(cond["load_n"]),
                    n_snapshots=n_snap,
                    total_life_sec=float((n_snap - 1) * SNAPSHOT_INTERVAL_SEC),
                    path=bearing_dir,
                )
            )
    return discovered


def assign_degradation_stage(rul_pct: float) -> int:
    """Map remaining useful life percentage [0, 100] to 4 degradation stages.

    0 = Healthy (RUL >= 70%)
    1 = Early / Incipient Degradation (40% <= RUL < 70%)
    2 = Moderate Fault Progression (15% <= RUL < 40%)
    3 = Severe / Critical Failure (RUL < 15%)
    """
    if rul_pct >= 70.0:
        return 0
    if rul_pct >= 40.0:
        return 1
    if rul_pct >= 15.0:
        return 2
    return 3


STAGE_LABELS: Dict[int, str] = {
    0: "Healthy",
    1: "Early Degradation",
    2: "Moderate Fault",
    3: "Critical Failure",
}


def load_bearing_snapshots(
    meta: BearingMetadata,
    max_snapshots: Optional[int] = None,
    include_temperature: bool = True,
) -> List[Tuple[int, float, np.ndarray, np.ndarray, Optional[float]]]:
    """Stream raw snapshots for a bearing in chronological order.

    Returns list of tuples:
      (snapshot_idx, elapsed_sec, horiz_acc, vert_acc, mean_temp_c)
    """
    acc_files = _sorted_snapshot_files(meta.path, "acc")
    if max_snapshots is not None:
        acc_files = acc_files[:max_snapshots]

    temp_map: Dict[int, Path] = {}
    if include_temperature:
        for t_file in _sorted_snapshot_files(meta.path, "temp"):
            m = TEMP_FILE_PATTERN.match(t_file.name)
            if m:
                temp_map[int(m.group(1))] = t_file

    results: List[Tuple[int, float, np.ndarray, np.ndarray, Optional[float]]] = []
    for idx, acc_path in enumerate(acc_files):
        m = ACC_FILE_PATTERN.match(acc_path.name)
        snap_num = int(m.group(1)) if m else idx + 1
        horiz, vert = read_accelerometer_csv(acc_path)
        temp_val = (
            read_temperature_csv(temp_map[snap_num])
            if (include_temperature and snap_num in temp_map)
            else None
        )
        elapsed_sec = float(idx * SNAPSHOT_INTERVAL_SEC)
        results.append((idx, elapsed_sec, horiz, vert, temp_val))
    return results
