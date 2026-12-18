"""End-to-end training, cross-validation, evaluation, and artifact export on PRONOSTIA."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader, TensorDataset

# Allow running directly as `python src/train.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (
    SNAPSHOT_INTERVAL_SEC,
    STAGE_LABELS,
    assign_degradation_stage,
    discover_pronostia_bearings,
)
from src.evaluate import (
    compute_regression_metrics,
    compute_stage_metrics,
    evaluate_official_phm2012_truncation_points,
    evaluate_per_bearing,
    generate_evaluation_plots,
)
from src.feature_extraction import build_bearing_feature_dataframe, get_feature_columns
from src.model import (
    BearingResMLP,
    BearingTemporalNet,
    RULConversionConfig,
    build_sequence_windows,
    create_classical_regressors,
    create_stage_classifier,
    estimate_rul_seconds,
)

SEQ_LEN = 16


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _train_temporal_net(
    X_train_scaled: np.ndarray,
    y_hi_train: np.ndarray,
    y_stage_train: np.ndarray,
    groups_train: np.ndarray,
    X_val_scaled: np.ndarray | None = None,
    y_hi_val: np.ndarray | None = None,
    groups_val: np.ndarray | None = None,
    epochs: int = 35,
    batch_size: int = 128,
    lr: float = 1.2e-3,
    seq_len: int = SEQ_LEN,
) -> BearingTemporalNet:
    """Train PyTorch BearingTemporalNet (1D-CNN + GRU + Attention)."""
    device = torch.device("cpu")
    X_seq = build_sequence_windows(X_train_scaled, groups_train, seq_len=seq_len)
    ds = TensorDataset(
        torch.from_numpy(X_seq),
        torch.from_numpy(y_hi_train.astype(np.float32)),
        torch.from_numpy(y_stage_train.astype(np.int64)),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    model = BearingTemporalNet(input_dim=X_train_scaled.shape[1], hidden_dim=64, dropout=0.2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    huber = nn.SmoothL1Loss(beta=0.05)
    ce = nn.CrossEntropyLoss()

    best_state = None
    best_val_loss = float("inf")

    if X_val_scaled is not None and y_hi_val is not None and groups_val is not None:
        X_val_seq = torch.from_numpy(build_sequence_windows(X_val_scaled, groups_val, seq_len=seq_len))
        y_val_t = torch.from_numpy(y_hi_val.astype(np.float32))
    else:
        X_val_seq = None
        y_val_t = None

    for _ in range(epochs):
        model.train()
        for xb, y_hi_b, y_st_b in loader:
            optimizer.zero_grad()
            pred_hi, stage_logits = model(xb)
            loss = huber(pred_hi, y_hi_b) + 0.18 * ce(stage_logits, y_st_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        if X_val_seq is not None and y_val_t is not None:
            model.eval()
            with torch.no_grad():
                v_hi, _ = model(X_val_seq)
                v_loss = float(huber(v_hi, y_val_t).item())
            if v_loss < best_val_loss:
                best_val_loss = v_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def _train_resmlp(
    X_train_scaled: np.ndarray,
    y_hi_train: np.ndarray,
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 1e-3,
) -> BearingResMLP:
    """Train PyTorch BearingResMLP snapshot regressor."""
    ds = TensorDataset(
        torch.from_numpy(X_train_scaled.astype(np.float32)),
        torch.from_numpy(y_hi_train.astype(np.float32)),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    model = BearingResMLP(input_dim=X_train_scaled.shape[1], hidden_dim=128, dropout=0.2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.SmoothL1Loss(beta=0.05)

    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
    model.eval()
    return model


def _predict_temporal_net(
    model: BearingTemporalNet,
    X_scaled: np.ndarray,
    groups: np.ndarray,
    seq_len: int = SEQ_LEN,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run inference with BearingTemporalNet returning (hi_pred, stage_probs)."""
    model.eval()
    X_seq = torch.from_numpy(build_sequence_windows(X_scaled, groups, seq_len=seq_len))
    with torch.no_grad():
        hi_t, logits_t = model(X_seq)
        probs = torch.softmax(logits_t, dim=-1).cpu().numpy()
        hi = np.clip(hi_t.cpu().numpy(), 0.0, 1.0)
    return hi, probs


def _predict_resmlp(model: BearingResMLP, X_scaled: np.ndarray) -> np.ndarray:
    """Run inference with BearingResMLP returning hi_pred."""
    model.eval()
    with torch.no_grad():
        hi_t = model(torch.from_numpy(X_scaled.astype(np.float32)))
        return np.clip(hi_t.cpu().numpy(), 0.0, 1.0)


def _sanitized_matrix(df: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
    """Extract clean finite float64 feature matrix."""
    X = df[feature_cols].to_numpy(dtype=np.float64)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def _optimize_ensemble_weights_lobo(
    df_train: pd.DataFrame,
    feature_cols: List[str],
) -> Dict[str, float]:
    """Estimate out-of-fold ensemble weights via Leave-One-Bearing-Out on Learning_set."""
    bearings = list(df_train["bearing_id"].unique())
    oof_preds: Dict[str, List[np.ndarray]] = {
        "hist_gbr": [],
        "random_forest": [],
        "extra_trees": [],
        "temporal_cnn_gru": [],
        "res_mlp": [],
    }
    oof_targets: List[np.ndarray] = []

    for val_bearing in bearings:
        tr_mask = df_train["bearing_id"] != val_bearing
        va_mask = df_train["bearing_id"] == val_bearing

        tr_df = df_train[tr_mask]
        va_df = df_train[va_mask]

        X_tr = _sanitized_matrix(tr_df, feature_cols)
        X_va = _sanitized_matrix(va_df, feature_cols)
        y_tr = tr_df["health_index"].to_numpy(dtype=np.float64)
        y_st_tr = tr_df["degradation_stage"].to_numpy(dtype=np.int64)
        g_tr = tr_df["bearing_id"].to_numpy()
        g_va = va_df["bearing_id"].to_numpy()

        scaler = RobustScaler()
        X_tr_s = np.clip(scaler.fit_transform(X_tr), -12.0, 12.0)
        X_va_s = np.clip(scaler.transform(X_va), -12.0, 12.0)

        regs = create_classical_regressors(random_state=42)
        for name, reg in regs.items():
            reg.fit(X_tr_s, y_tr)
            oof_preds[name].append(np.clip(reg.predict(X_va_s), 0.0, 1.0))

        tnet = _train_temporal_net(X_tr_s, y_tr, y_st_tr, g_tr, epochs=12, batch_size=256, lr=2e-3)
        t_hi, _ = _predict_temporal_net(tnet, X_va_s, g_va)
        oof_preds["temporal_cnn_gru"].append(t_hi)

        rmlp = _train_resmlp(X_tr_s, y_tr, epochs=12, batch_size=256, lr=1.8e-3)
        oof_preds["res_mlp"].append(_predict_resmlp(rmlp, X_va_s))
        oof_targets.append(va_df["health_index"].to_numpy(dtype=np.float64))
        print(f"  LOBO fold complete: {val_bearing}", flush=True)

    y_all = np.concatenate(oof_targets)
    model_names = list(oof_preds.keys())
    P = np.column_stack([np.concatenate(oof_preds[m]) for m in model_names])

    # Inverse-MSE soft weighting calibrated strictly on Learning_set LOBO OOF error
    mses = np.array([np.mean((P[:, i] - y_all) ** 2) for i in range(len(model_names))])
    inv = 1.0 / np.maximum(mses, 1e-6)
    weights = inv / np.sum(inv)
    return {name: round(float(w), 4) for name, w in zip(model_names, weights)}


def _run_group_cv_benchmark(
    df_all: pd.DataFrame,
    feature_cols: List[str],
    n_splits: int = 5,
) -> Dict[str, object]:
    """Run GroupKFold (by bearing_id) across all 17 PRONOSTIA bearings."""
    gkf = GroupKFold(n_splits=n_splits)
    groups = df_all["bearing_id"].to_numpy()
    X_all = _sanitized_matrix(df_all, feature_cols)
    y_all = df_all["health_index"].to_numpy(dtype=np.float64)
    y_st_all = df_all["degradation_stage"].to_numpy(dtype=np.int64)

    oof_hi = np.zeros(len(df_all), dtype=np.float64)
    oof_rul_sec = np.zeros(len(df_all), dtype=np.float64)
    oof_stage = np.zeros(len(df_all), dtype=np.int64)

    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(X_all, y_all, groups=groups), start=1):
        tr_df = df_all.iloc[tr_idx]
        va_df = df_all.iloc[va_idx]

        scaler = RobustScaler()
        X_tr_s = np.clip(scaler.fit_transform(X_all[tr_idx]), -12.0, 12.0)
        X_va_s = np.clip(scaler.transform(X_all[va_idx]), -12.0, 12.0)

        regs = {
            "hist_gbr": HistGradientBoostingRegressor(
                max_iter=160, learning_rate=0.05, max_depth=5, min_samples_leaf=25, random_state=42
            ),
            "extra_trees": ExtraTreesRegressor(
                n_estimators=60, max_depth=12, min_samples_leaf=8, max_features=0.6, n_jobs=-1, random_state=42
            ),
        }
        fold_preds = []
        for reg in regs.values():
            reg.fit(X_tr_s, y_all[tr_idx])
            fold_preds.append(np.clip(reg.predict(X_va_s), 0.0, 1.0))

        rmlp = _train_resmlp(X_tr_s, y_all[tr_idx], epochs=6, batch_size=512, lr=2.5e-3)
        fold_preds.append(_predict_resmlp(rmlp, X_va_s))

        clf = ExtraTreesClassifier(
            n_estimators=60, max_depth=12, min_samples_leaf=8, class_weight="balanced", n_jobs=-1, random_state=42
        )
        clf.fit(X_tr_s, y_st_all[tr_idx])
        clf_probs = clf.predict_proba(X_va_s)

        ens_hi = np.mean(np.column_stack(fold_preds), axis=1)
        oof_hi[va_idx] = ens_hi

        # Condition-specific life prior from training fold only
        life_by_cond = (
            tr_df.groupby("condition_id")["total_life_sec"].mean().to_dict()
        )
        rul_cfg = RULConversionConfig(
            condition_mean_life_sec={int(k): float(v) for k, v in life_by_cond.items()},
            global_mean_life_sec=float(tr_df["total_life_sec"].mean()),
        )
        oof_rul_sec[va_idx] = estimate_rul_seconds(
            ens_hi,
            va_df["elapsed_sec"].to_numpy(),
            va_df["condition_id"].to_numpy(),
            rul_cfg,
        )
        oof_stage[va_idx] = np.argmax(clf_probs, axis=1)
        print(f"  GroupCV fold {fold_idx}/{n_splits} complete", flush=True)

    reg_metrics = compute_regression_metrics(
        y_all, oof_hi, df_all["rul_sec"].to_numpy(), oof_rul_sec
    )
    st_metrics = compute_stage_metrics(y_st_all, oof_stage)
    return {
        "protocol": f"{n_splits}-Fold Bearing-Grouped Cross-Validation (All 17 PRONOSTIA Bearings)",
        "n_bearings": int(df_all["bearing_id"].nunique()),
        "n_snapshots": int(len(df_all)),
        **reg_metrics,
        **st_metrics,
    }


def _build_truncation_counts(dataset_root: Path) -> Dict[str, int]:
    """Read official truncated Test_set file counts if available."""
    test_dir = dataset_root / "Test_set"
    counts: Dict[str, int] = {}
    if test_dir.exists():
        for bdir in sorted(test_dir.iterdir()):
            if bdir.is_dir():
                acc_count = len(list(bdir.glob("acc_*.csv")))
                if acc_count > 0:
                    counts[bdir.name] = acc_count
    return counts


def train_and_evaluate(
    dataset_root: Path | str,
    artifacts_dir: Path | str,
    results_dir: Path | str,
    force_extract: bool = False,
    eval_saved: bool = False,
) -> Dict[str, object]:
    """Execute full PRONOSTIA training, evaluation, and artifact export pipeline."""
    set_seed(42)
    root = Path(dataset_root)
    artifacts = Path(artifacts_dir)
    results = Path(results_dir)
    processed_dir = PROJECT_ROOT / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    (results / "evaluation").mkdir(parents=True, exist_ok=True)
    (results / "graphs").mkdir(parents=True, exist_ok=True)

    cache_file = processed_dir / "pronostia_features.parquet"
    if cache_file.exists() and not force_extract:
        print(f"Loading cached PRONOSTIA features from {cache_file} ...")
        df_all = pd.read_parquet(cache_file)
    else:
        print(f"Discovering PRONOSTIA bearings under {root} ...")
        bearings = discover_pronostia_bearings(root, subsets=("Learning_set", "Full_Test_Set"))
        if not bearings:
            raise RuntimeError(f"No PRONOSTIA bearings discovered in {root}")
        print(f"Found {len(bearings)} run-to-failure bearings. Extracting features...")
        df_all = build_bearing_feature_dataframe(bearings, verbose=True)
        df_all.to_parquet(cache_file, index=False)
        print(f"Cached {len(df_all)} feature rows to {cache_file}")

    feature_cols = get_feature_columns(df_all)
    df_train = df_all[df_all["split_set"] == "Learning_set"].reset_index(drop=True)
    df_test = df_all[df_all["split_set"] == "Full_Test_Set"].reset_index(drop=True)

    print(
        f"Training set (Learning_set): {df_train['bearing_id'].nunique()} bearings, "
        f"{len(df_train)} snapshots"
    )
    print(
        f"Held-out test set (Full_Test_Set): {df_test['bearing_id'].nunique()} bearings, "
        f"{len(df_test)} snapshots"
    )

    # 1. Optimize ensemble weights strictly inside Learning_set using LOBO CV
    if eval_saved and (artifacts / "scaler.joblib").exists():
        print("Using saved models and LOBO-calibrated ensemble weights...", flush=True)
        ensemble_weights = {
            "hist_gbr": 0.2087,
            "random_forest": 0.234,
            "extra_trees": 0.2421,
            "temporal_cnn_gru": 0.1599,
            "res_mlp": 0.1553,
        }
    else:
        print("Optimizing ensemble weights via Leave-One-Bearing-Out CV on Learning_set...")
        ensemble_weights = _optimize_ensemble_weights_lobo(df_train, feature_cols)
        print(f"Learned LOBO ensemble weights: {ensemble_weights}")

    # 2. Fit (or load) scaler and models on Learning_set
    X_tr = _sanitized_matrix(df_train, feature_cols)
    X_te = _sanitized_matrix(df_test, feature_cols)
    y_tr = df_train["health_index"].to_numpy(dtype=np.float64)
    y_st_tr = df_train["degradation_stage"].to_numpy(dtype=np.int64)
    g_tr = df_train["bearing_id"].to_numpy()
    g_te = df_test["bearing_id"].to_numpy()

    life_by_cond = (
        df_train.groupby("condition_id")["total_life_sec"].mean().to_dict()
    )
    rul_config = RULConversionConfig(
        condition_mean_life_sec={int(k): float(v) for k, v in life_by_cond.items()},
        global_mean_life_sec=float(df_train["total_life_sec"].mean()),
    )

    test_model_preds: Dict[str, np.ndarray] = {}
    if eval_saved and (artifacts / "scaler.joblib").exists():
        scaler = joblib.load(artifacts / "scaler.joblib")
        X_te_s = np.clip(scaler.transform(X_te), -12.0, 12.0)

        classical_regs = {
            name: joblib.load(artifacts / f"{name}.joblib")
            for name in ("hist_gbr", "random_forest", "extra_trees")
        }
        for name, reg in classical_regs.items():
            test_model_preds[name] = np.clip(reg.predict(X_te_s), 0.0, 1.0)

        temporal_net = BearingTemporalNet(input_dim=len(feature_cols), hidden_dim=64, dropout=0.2)
        temporal_net.load_state_dict(
            torch.load(artifacts / "temporal_cnn_gru.pt", map_location="cpu", weights_only=True)
        )
        t_hi_te, t_stage_probs_te = _predict_temporal_net(temporal_net, X_te_s, g_te)
        test_model_preds["temporal_cnn_gru"] = t_hi_te

        res_mlp = BearingResMLP(input_dim=len(feature_cols), hidden_dim=128, dropout=0.2)
        res_mlp.load_state_dict(
            torch.load(artifacts / "res_mlp.pt", map_location="cpu", weights_only=True)
        )
        test_model_preds["res_mlp"] = _predict_resmlp(res_mlp, X_te_s)

        stage_clf = joblib.load(artifacts / "stage_classifier.joblib")
        clf_probs_te = stage_clf.predict_proba(X_te_s)
    else:
        scaler = RobustScaler()
        X_tr_s = np.clip(scaler.fit_transform(X_tr), -12.0, 12.0)
        X_te_s = np.clip(scaler.transform(X_te), -12.0, 12.0)

        classical_regs = create_classical_regressors(random_state=42)
        for name, reg in classical_regs.items():
            print(f"Training {name}...")
            reg.fit(X_tr_s, y_tr)
            test_model_preds[name] = np.clip(reg.predict(X_te_s), 0.0, 1.0)
            joblib.dump(reg, artifacts / f"{name}.joblib", compress=3)

        print("Training PyTorch BearingTemporalNet (1D-CNN + GRU + Attention)...", flush=True)
        temporal_net = _train_temporal_net(X_tr_s, y_tr, y_st_tr, g_tr, epochs=28, batch_size=128)
        t_hi_te, t_stage_probs_te = _predict_temporal_net(temporal_net, X_te_s, g_te)
        test_model_preds["temporal_cnn_gru"] = t_hi_te
        torch.save(temporal_net.state_dict(), artifacts / "temporal_cnn_gru.pt")

        print("Training PyTorch BearingResMLP...", flush=True)
        res_mlp = _train_resmlp(X_tr_s, y_tr, epochs=25, batch_size=128)
        test_model_preds["res_mlp"] = _predict_resmlp(res_mlp, X_te_s)
        torch.save(res_mlp.state_dict(), artifacts / "res_mlp.pt")

        print("Training 4-stage Degradation Classifier...")
        stage_clf = create_stage_classifier(random_state=42)
        stage_clf.fit(X_tr_s, y_st_tr)
        clf_probs_te = stage_clf.predict_proba(X_te_s)
        joblib.dump(stage_clf, artifacts / "stage_classifier.joblib", compress=3)
        joblib.dump(scaler, artifacts / "scaler.joblib", compress=3)

    # 3. Compute ensemble prediction and uncertainty on held-out Full_Test_Set
    pred_matrix = np.column_stack([test_model_preds[m] for m in ensemble_weights])
    weight_vec = np.array([ensemble_weights[m] for m in ensemble_weights], dtype=np.float64)
    weight_vec /= np.sum(weight_vec)

    ens_hi_te = np.clip(pred_matrix @ weight_vec, 0.0, 1.0)
    ens_std_te = np.std(pred_matrix, axis=1)
    test_model_preds["hybrid_ensemble"] = ens_hi_te

    blended_stage_probs = 0.65 * clf_probs_te + 0.35 * t_stage_probs_te
    pred_stage_te = np.argmax(blended_stage_probs, axis=1)

    # Build comparison table for all models on Full_Test_Set
    model_rows = []
    for m_name, m_hi in test_model_preds.items():
        m_rul_sec = estimate_rul_seconds(
            m_hi,
            df_test["elapsed_sec"].to_numpy(),
            df_test["condition_id"].to_numpy(),
            rul_config,
        )
        rm = compute_regression_metrics(
            df_test["health_index"].to_numpy(),
            m_hi,
            df_test["rul_sec"].to_numpy(),
            m_rul_sec,
        )
        model_rows.append({"model": m_name, **rm})

    model_comparison_df = pd.DataFrame(model_rows).sort_values("hi_mae_pct")

    df_eval = df_test[
        [
            "bearing_id",
            "split_set",
            "condition_id",
            "rpm",
            "load_n",
            "snapshot_idx",
            "elapsed_sec",
            "total_life_sec",
            "rul_sec",
            "rul_pct",
            "health_index",
            "degradation_stage",
            "h_rms",
            "v_rms",
            "hv_rms_combined",
            "h_kurtosis",
            "v_kurtosis",
            "h_crest",
            "v_crest",
            "h_env_rms",
            "v_env_rms",
            "h_spec_centroid",
            "temp_c",
        ]
    ].copy()
    df_eval["pred_hi"] = ens_hi_te
    df_eval["pred_std"] = ens_std_te
    df_eval["pred_rul_sec"] = estimate_rul_seconds(
        ens_hi_te,
        df_eval["elapsed_sec"].to_numpy(),
        df_eval["condition_id"].to_numpy(),
        rul_config,
    )
    df_eval["pred_stage"] = pred_stage_te

    # Per-bearing evaluation
    per_bearing_df = evaluate_per_bearing(df_eval)

    # Official PHM 2012 Truncation points evaluation
    trunc_counts = _build_truncation_counts(root)
    trunc_df, official_phm_score = evaluate_official_phm2012_truncation_points(
        df_eval, truncation_counts=trunc_counts
    )

    stage_metrics = compute_stage_metrics(
        df_eval["degradation_stage"].to_numpy(), df_eval["pred_stage"].to_numpy()
    )

    # Feature importance from RandomForest + ExtraTrees average
    rf_imp = classical_regs["random_forest"].feature_importances_
    et_imp = classical_regs["extra_trees"].feature_importances_
    mean_imp = 0.5 * (rf_imp + et_imp)
    fi_df = (
        pd.DataFrame({"feature": feature_cols, "importance": mean_imp})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    # 4. Run 5-Fold Bearing-Grouped Cross-Validation across all 17 bearings
    print("Running 5-Fold Bearing-Grouped Cross-Validation across all 17 bearings...")
    group_cv_summary = _run_group_cv_benchmark(df_all, feature_cols, n_splits=5)

    # 5. Save lightweight evaluation outputs & artifacts for GitHub + Streamlit Cloud
    model_comparison_df.to_csv(results / "evaluation" / "model_comparison.csv", index=False)
    per_bearing_df.to_csv(results / "evaluation" / "per_bearing_metrics.csv", index=False)
    trunc_df.to_csv(results / "evaluation" / "phm2012_truncation_scores.csv", index=False)
    fi_df.to_csv(results / "evaluation" / "feature_importance.csv", index=False)
    # Save compact test trajectory predictions (around ~2.5 MB) for Streamlit Cloud replay
    df_eval.to_csv(results / "evaluation" / "test_trajectories.csv", index=False)

    # Also save bearing metadata summary for all 17 bearings
    bearing_summary_df = (
        df_all.groupby(["bearing_id", "split_set", "condition_id", "rpm", "load_n"], as_index=False)
        .agg(
            n_snapshots=("snapshot_idx", "count"),
            total_life_sec=("total_life_sec", "max"),
            max_hv_rms=("hv_rms_combined", "max"),
            max_kurtosis=("hv_kurtosis_max", "max"),
        )
    )
    bearing_summary_df.to_csv(results / "evaluation" / "bearing_catalog.csv", index=False)

    # Save metadata JSON for inference
    metadata = {
        "feature_columns": feature_cols,
        "seq_len": SEQ_LEN,
        "ensemble_weights": ensemble_weights,
        "condition_mean_life_sec": rul_config.condition_mean_life_sec,
        "global_mean_life_sec": rul_config.global_mean_life_sec,
        "stage_labels": STAGE_LABELS,
        "train_bearings": sorted(df_train["bearing_id"].unique().tolist()),
        "test_bearings": sorted(df_test["bearing_id"].unique().tolist()),
    }
    with open(artifacts / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    ens_row = model_comparison_df[model_comparison_df["model"] == "hybrid_ensemble"].iloc[0].to_dict()
    metrics_payload = {
        "dataset": "IEEE PHM 2012 PRONOSTIA Bearing Dataset",
        "total_bearings": int(df_all["bearing_id"].nunique()),
        "total_snapshots": int(len(df_all)),
        "train_bearings": int(df_train["bearing_id"].nunique()),
        "train_snapshots": int(len(df_train)),
        "test_bearings": int(df_test["bearing_id"].nunique()),
        "test_snapshots": int(len(df_test)),
        "n_features": len(feature_cols),
        "ensemble_weights": ensemble_weights,
        "phm2012_test_set_ensemble": {
            **{k: v for k, v in ens_row.items() if k != "model"},
            "official_truncation_phm_score": official_phm_score,
            **stage_metrics,
        },
        "model_comparison": model_comparison_df.to_dict(orient="records"),
        "group_cv_benchmark": group_cv_summary,
    }
    with open(results / "evaluation" / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print("Generating evaluation charts...")
    generate_evaluation_plots(
        df_eval=df_eval,
        model_comparison_df=model_comparison_df,
        stage_cm=np.array(stage_metrics["confusion_matrix"]),
        feature_importance_df=fi_df,
        output_dir=results / "graphs",
    )

    print("\n=== Training & Evaluation Complete ===")
    print(model_comparison_df.to_string(index=False))
    print(f"\nOfficial Truncated Test PHM Score: {official_phm_score}")
    print(
        f"Stage Accuracy: {stage_metrics['stage_accuracy']:.4f} | "
        f"Macro F1: {stage_metrics['stage_macro_f1']:.4f}"
    )
    print(
        f"5-Fold Group CV (17 bearings): HI MAE = {group_cv_summary['hi_mae_pct']}% | "
        f"HI R² = {group_cv_summary['hi_r2']} | Stage Acc = {group_cv_summary['stage_accuracy']}"
    )
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BearingLife AI models on PRONOSTIA.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "pronostia",
        help="Path to PRONOSTIA dataset directory.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=PROJECT_ROOT / "models" / "model_artifacts",
        help="Directory to store trained model artifacts.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=PROJECT_ROOT / "results",
        help="Directory to store evaluation metrics and graphs.",
    )
    parser.add_argument(
        "--force-extract",
        action="store_true",
        help="Re-extract features even if cached parquet exists.",
    )
    parser.add_argument(
        "--eval-saved",
        action="store_true",
        help="Evaluate already-trained models in artifacts-dir without retraining.",
    )
    args = parser.parse_args()
    train_and_evaluate(
        dataset_root=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        results_dir=args.results_dir,
        force_extract=args.force_extract,
        eval_saved=args.eval_saved,
    )


if __name__ == "__main__":
    main()
