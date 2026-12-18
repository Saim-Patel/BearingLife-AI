"""Evaluation metrics, IEEE PHM 2012 scoring, and diagnostic plot generation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from src.data_loader import STAGE_LABELS

# Official IEEE PHM 2012 truncated-test actual RULs (from IEEEPHM2012-Challenge-Details.pdf)
OFFICIAL_PHM2012_ACTUAL_RUL_SEC: Dict[str, float] = {
    "Bearing1_3": 5730.0,
    "Bearing1_4": 339.0,
    "Bearing1_5": 1610.0,
    "Bearing1_6": 1460.0,
    "Bearing1_7": 7570.0,
    "Bearing2_3": 7530.0,
    "Bearing2_4": 1390.0,
    "Bearing2_5": 3090.0,
    "Bearing2_6": 1290.0,
    "Bearing2_7": 580.0,
    "Bearing3_3": 820.0,
}


def phm2012_score_single(actual_rul_sec: float, pred_rul_sec: float) -> Tuple[float, float]:
    """Compute IEEE PHM 2012 percent error (%Er_i) and score A_i for one test point.

    Early predictions (%Er > 0) are penalized lightly (decay scale 20);
    late predictions (%Er <= 0) are penalized 4x more heavily (decay scale 5).
    """
    actual = max(float(actual_rul_sec), 1.0)
    err_pct = 100.0 * (actual - float(pred_rul_sec)) / actual
    if err_pct <= 0.0:
        score = float(np.exp(-np.log(0.5) * (err_pct / 5.0)))
    else:
        score = float(np.exp(np.log(0.5) * (err_pct / 20.0)))
    return float(err_pct), float(np.clip(score, 0.0, 1.0))


def compute_regression_metrics(
    y_true_hi: np.ndarray,
    y_pred_hi: np.ndarray,
    y_true_rul_sec: np.ndarray,
    y_pred_rul_sec: np.ndarray,
) -> Dict[str, float]:
    """Compute regression metrics on Health Index (%) and RUL (seconds)."""
    true_pct = np.asarray(y_true_hi, dtype=np.float64) * 100.0
    pred_pct = np.clip(np.asarray(y_pred_hi, dtype=np.float64), 0.0, 1.0) * 100.0
    true_sec = np.asarray(y_true_rul_sec, dtype=np.float64)
    pred_sec = np.maximum(np.asarray(y_pred_rul_sec, dtype=np.float64), 0.0)

    hi_mae = float(mean_absolute_error(true_pct, pred_pct))
    hi_rmse = float(np.sqrt(mean_squared_error(true_pct, pred_pct)))
    hi_r2 = float(r2_score(true_pct, pred_pct))

    sec_mae = float(mean_absolute_error(true_sec, pred_sec))
    sec_rmse = float(np.sqrt(mean_squared_error(true_sec, pred_sec)))
    sec_r2 = float(r2_score(true_sec, pred_sec))

    # Mean PHM score across active degradation zone (true_sec >= 60s to avoid /0 distortion)
    active_mask = true_sec >= 60.0
    if np.any(active_mask):
        scores = [
            phm2012_score_single(a, p)[1]
            for a, p in zip(true_sec[active_mask], pred_sec[active_mask])
        ]
        phm_traj_score = float(np.mean(scores))
    else:
        phm_traj_score = 0.0

    return {
        "hi_mae_pct": round(hi_mae, 4),
        "hi_rmse_pct": round(hi_rmse, 4),
        "hi_r2": round(hi_r2, 4),
        "rul_mae_sec": round(sec_mae, 2),
        "rul_rmse_sec": round(sec_rmse, 2),
        "rul_r2": round(sec_r2, 4),
        "phm_trajectory_score": round(phm_traj_score, 4),
    }


def compute_stage_metrics(
    y_true_stage: np.ndarray,
    y_pred_stage: np.ndarray,
) -> Dict[str, object]:
    """Compute classification accuracy, macro F1, and confusion matrix."""
    acc = float(accuracy_score(y_true_stage, y_pred_stage))
    macro_f1 = float(f1_score(y_true_stage, y_pred_stage, average="macro", zero_division=0))
    cm = confusion_matrix(y_true_stage, y_pred_stage, labels=[0, 1, 2, 3])
    return {
        "stage_accuracy": round(acc, 4),
        "stage_macro_f1": round(macro_f1, 4),
        "confusion_matrix": cm.tolist(),
        "stage_labels": [STAGE_LABELS[i] for i in range(4)],
    }


def evaluate_per_bearing(df_eval: pd.DataFrame) -> pd.DataFrame:
    """Summarize Health Index and RUL prediction metrics per bearing."""
    rows: List[Dict[str, object]] = []
    for bearing_id, g in df_eval.groupby("bearing_id", sort=False):
        m = compute_regression_metrics(
            g["health_index"].to_numpy(),
            g["pred_hi"].to_numpy(),
            g["rul_sec"].to_numpy(),
            g["pred_rul_sec"].to_numpy(),
        )
        stage_acc = float(
            accuracy_score(g["degradation_stage"].to_numpy(), g["pred_stage"].to_numpy())
        )
        rows.append(
            {
                "bearing_id": bearing_id,
                "condition_id": int(g["condition_id"].iloc[0]),
                "n_snapshots": int(len(g)),
                "total_life_sec": float(g["total_life_sec"].iloc[0]),
                "hi_mae_pct": m["hi_mae_pct"],
                "hi_rmse_pct": m["hi_rmse_pct"],
                "hi_r2": m["hi_r2"],
                "rul_mae_sec": m["rul_mae_sec"],
                "rul_rmse_sec": m["rul_rmse_sec"],
                "stage_accuracy": round(stage_acc, 4),
            }
        )
    return pd.DataFrame(rows)


def evaluate_official_phm2012_truncation_points(
    df_eval: pd.DataFrame,
    truncation_counts: Optional[Dict[str, int]] = None,
) -> Tuple[pd.DataFrame, float]:
    """Evaluate predictions at the official IEEE PHM 2012 Test_set truncation instants.

    If `truncation_counts` is provided (mapping bearing_id -> truncated file count),
    reads the prediction at that exact snapshot index and compares against the
    remaining life (`total_life_sec - elapsed_sec`).
    """
    rows: List[Dict[str, object]] = []
    for bearing_id, g in df_eval.groupby("bearing_id", sort=False):
        g = g.sort_values("snapshot_idx").reset_index(drop=True)
        if truncation_counts and bearing_id in truncation_counts:
            idx = min(max(truncation_counts[bearing_id] - 1, 0), len(g) - 1)
        else:
            # Mid-late truncation fallback (60% life elapsed)
            idx = int(0.6 * (len(g) - 1))

        row = g.iloc[idx]
        actual_rul = float(row["rul_sec"])
        pred_rul = float(row["pred_rul_sec"])
        err_pct, score = phm2012_score_single(actual_rul, pred_rul)
        rows.append(
            {
                "bearing_id": bearing_id,
                "truncation_snapshot": int(row["snapshot_idx"]) + 1,
                "elapsed_sec": float(row["elapsed_sec"]),
                "actual_rul_sec": round(actual_rul, 1),
                "pred_rul_sec": round(pred_rul, 1),
                "pred_hi_pct": round(float(row["pred_hi"]) * 100.0, 2),
                "error_pct": round(err_pct, 2),
                "phm2012_score": round(score, 4),
            }
        )

    res_df = pd.DataFrame(rows)
    mean_score = float(res_df["phm2012_score"].mean()) if not res_df.empty else 0.0
    return res_df, round(mean_score, 4)


def generate_evaluation_plots(
    df_eval: pd.DataFrame,
    model_comparison_df: pd.DataFrame,
    stage_cm: np.ndarray,
    feature_importance_df: pd.DataFrame,
    output_dir: Path | str,
) -> List[Path]:
    """Save publication-grade evaluation figures to `results/graphs/`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    plt.rcParams.update(
        {
            "figure.facecolor": "#0B111E",
            "axes.facecolor": "#131C2E",
            "axes.edgecolor": "#2B3B55",
            "axes.labelcolor": "#E6EEF8",
            "text.color": "#E6EEF8",
            "xtick.color": "#A7B7CC",
            "ytick.color": "#A7B7CC",
            "grid.color": "#223047",
            "grid.alpha": 0.6,
        }
    )

    # 1. Model Comparison Bar Chart (Health Index MAE & R2)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    mc = model_comparison_df.sort_values("hi_mae_pct", ascending=True)
    axes[0].barh(mc["model"], mc["hi_mae_pct"], color="#00D4FF")
    axes[0].set_xlabel("Health Index MAE (% points, lower is better)")
    axes[0].set_title("Test Set Error by Model")
    axes[0].grid(axis="x")

    axes[1].barh(mc["model"], mc["hi_r2"], color="#2EE59D")
    axes[1].set_xlabel("Health Index R² (higher is better)")
    axes[1].set_title("Test Set R² by Model")
    axes[1].grid(axis="x")
    plt.tight_layout()
    p1 = out / "model_comparison.png"
    fig.savefig(p1, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. Parity Plot (Actual vs Predicted Health Index %)
    fig, ax = plt.subplots(figsize=(6.5, 6.0))
    actual_pct = df_eval["health_index"].to_numpy() * 100.0
    pred_pct = df_eval["pred_hi"].to_numpy() * 100.0
    ax.scatter(actual_pct, pred_pct, s=8, alpha=0.25, color="#00D4FF", label="Test Snapshots")
    ax.plot([0, 100], [0, 100], "--", color="#FF9F43", lw=2, label="Ideal Parity (y = x)")
    ax.set_xlabel("Actual Health Index / Remaining Life (%)")
    ax.set_ylabel("Predicted Health Index / Remaining Life (%)")
    ax.set_title("PRONOSTIA Unseen Test Bearings: Actual vs Predicted Life %")
    ax.legend(facecolor="#131C2E", edgecolor="#2B3B55")
    ax.grid(True)
    p2 = out / "hi_parity_plot.png"
    fig.savefig(p2, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3. Sample Test Bearing Degradation Trajectories (6 representative bearings)
    sample_bearings = [
        b
        for b in ["Bearing1_3", "Bearing1_5", "Bearing1_7", "Bearing2_3", "Bearing2_5", "Bearing3_3"]
        if b in set(df_eval["bearing_id"])
    ]
    if not sample_bearings:
        sample_bearings = list(df_eval["bearing_id"].unique())[:6]

    n_panels = len(sample_bearings)
    n_cols = 2
    n_rows = int(np.ceil(n_panels / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13, 3.6 * n_rows), squeeze=False)
    for idx, b_id in enumerate(sample_bearings):
        r, c = divmod(idx, n_cols)
        ax = axes[r][c]
        sub = df_eval[df_eval["bearing_id"] == b_id].sort_values("elapsed_sec")
        t_min = sub["elapsed_sec"].to_numpy() / 60.0
        ax.plot(t_min, sub["health_index"] * 100.0, color="#2EE59D", lw=2.0, label="Actual HI %")
        ax.plot(t_min, sub["pred_hi"] * 100.0, color="#00D4FF", lw=1.6, alpha=0.9, label="Ensemble Pred HI %")
        ax.fill_between(
            t_min,
            np.clip((sub["pred_hi"] - sub["pred_std"]) * 100.0, 0, 100),
            np.clip((sub["pred_hi"] + sub["pred_std"]) * 100.0, 0, 100),
            color="#00D4FF",
            alpha=0.16,
            label="±1σ Uncertainty",
        )
        ax.set_title(f"{b_id} (Cond {int(sub['condition_id'].iloc[0])})")
        ax.set_xlabel("Elapsed Time (min)")
        ax.set_ylabel("Health Index (%)")
        ax.set_ylim(-2, 104)
        ax.grid(True)
        if idx == 0:
            ax.legend(loc="lower left", fontsize=8, facecolor="#131C2E", edgecolor="#2B3B55")

    for empty_idx in range(n_panels, n_rows * n_cols):
        r, c = divmod(empty_idx, n_cols)
        axes[r][c].axis("off")

    plt.tight_layout()
    p3 = out / "test_bearing_trajectories.png"
    fig.savefig(p3, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # 4. Degradation Stage Confusion Matrix
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(stage_cm, cmap="Blues")
    labels = [STAGE_LABELS[i] for i in range(4)]
    ax.set_xticks(range(4), labels=labels, rotation=20, ha="right")
    ax.set_yticks(range(4), labels=labels)
    ax.set_xlabel("Predicted Degradation Stage")
    ax.set_ylabel("Actual Degradation Stage")
    ax.set_title("4-Stage Degradation Confusion Matrix (Test Set)")
    thresh = stage_cm.max() * 0.5 if stage_cm.size else 0
    for i in range(4):
        for j in range(4):
            val = int(stage_cm[i, j])
            ax.text(
                j,
                i,
                f"{val}",
                ha="center",
                va="center",
                color="white" if val < thresh else "#0B111E",
                fontweight="bold",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    p4 = out / "stage_confusion_matrix.png"
    fig.savefig(p4, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4)

    # 5. Top Feature Importances
    if not feature_importance_df.empty:
        top_fi = feature_importance_df.head(18).iloc[::-1]
        fig, ax = plt.subplots(figsize=(9.5, 6.2))
        ax.barh(top_fi["feature"], top_fi["importance"], color="#FFB84D")
        ax.set_xlabel("Normalized Feature Importance")
        ax.set_title("Top 18 Vibration & Envelope Biomarkers for Bearing RUL")
        ax.grid(axis="x")
        plt.tight_layout()
        p5 = out / "feature_importance.png"
        fig.savefig(p5, dpi=160, bbox_inches="tight")
        plt.close(fig)
        saved.append(p5)

    return saved
