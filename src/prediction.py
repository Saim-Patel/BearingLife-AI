"""Inference and real-time bearing prognostics engine for BearingLife AI."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import torch

from src.data_loader import ACC_SAMPLING_RATE_HZ, STAGE_LABELS, parse_bearing_condition
from src.feature_extraction import add_causal_temporal_features, extract_snapshot_features
from src.model import (
    BearingResMLP,
    BearingTemporalNet,
    RULConversionConfig,
    build_sequence_windows,
    estimate_rul_seconds,
)


@dataclass
class PredictionResult:
    """Structured prognosis output for a single bearing snapshot."""

    health_index_pct: float
    uncertainty_pct: float
    predicted_rul_sec: float
    predicted_rul_min: float
    degradation_stage: int
    stage_label: str
    stage_probabilities: Dict[str, float]
    per_model_hi_pct: Dict[str, float]
    features: Dict[str, float]


class BearingLifePredictor:
    """Loads trained ML + PyTorch DL artifacts and runs online or batch inference."""

    def __init__(self, artifacts_dir: Path | str) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        meta_path = self.artifacts_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Model metadata not found at {meta_path}. Run training pipeline first."
            )

        with open(meta_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        self.feature_columns: List[str] = self.metadata["feature_columns"]
        self.seq_len: int = int(self.metadata.get("seq_len", 16))
        self.ensemble_weights: Dict[str, float] = self.metadata["ensemble_weights"]
        cond_life = {int(k): float(v) for k, v in self.metadata["condition_mean_life_sec"].items()}
        self.rul_config = RULConversionConfig(
            condition_mean_life_sec=cond_life,
            global_mean_life_sec=float(self.metadata["global_mean_life_sec"]),
        )

        scaler_npz = self.artifacts_dir / "scaler_params.npz"
        if scaler_npz.exists():
            sp = np.load(scaler_npz)
            self._scaler_center = sp["center"].astype(np.float64)
            self._scaler_scale = np.where(sp["scale"] == 0.0, 1.0, sp["scale"]).astype(np.float64)
            self.scaler = None
        else:
            self.scaler = joblib.load(self.artifacts_dir / "scaler.joblib")
            self._scaler_center = None
            self._scaler_scale = None

        self.stage_classifier = None
        stage_path = self.artifacts_dir / "stage_classifier.joblib"
        if stage_path.exists():
            try:
                self.stage_classifier = joblib.load(stage_path)
            except Exception:
                self.stage_classifier = None

        self.classical_models = {}
        for name in ("hist_gbr", "random_forest", "extra_trees"):
            m_path = self.artifacts_dir / f"{name}.joblib"
            if m_path.exists():
                try:
                    self.classical_models[name] = joblib.load(m_path)
                except Exception:
                    pass

        input_dim = len(self.feature_columns)
        self.temporal_net: Optional[BearingTemporalNet] = None
        tnet_path = self.artifacts_dir / "temporal_cnn_gru.pt"
        if tnet_path.exists():
            net = BearingTemporalNet(input_dim=input_dim, hidden_dim=64, dropout=0.2)
            net.load_state_dict(torch.load(tnet_path, map_location="cpu", weights_only=True))
            net.eval()
            self.temporal_net = net

        self.res_mlp: Optional[BearingResMLP] = None
        rmlp_path = self.artifacts_dir / "res_mlp.pt"
        if rmlp_path.exists():
            mlp = BearingResMLP(input_dim=input_dim, hidden_dim=128, dropout=0.2)
            mlp.load_state_dict(torch.load(rmlp_path, map_location="cpu", weights_only=True))
            mlp.eval()
            self.res_mlp = mlp

    def _prepare_matrix(self, df: pd.DataFrame) -> np.ndarray:
        """Align columns, sanitize values, and apply the fitted RobustScaler."""
        aligned = df.reindex(columns=self.feature_columns, fill_value=0.0)
        X = aligned.to_numpy(dtype=np.float64)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        if self._scaler_center is not None and self._scaler_scale is not None:
            X_scaled = (X - self._scaler_center) / self._scaler_scale
        else:
            X_scaled = self.scaler.transform(X)
        return np.clip(X_scaled, -12.0, 12.0)

    def predict_feature_dataframe(self, df_features: pd.DataFrame) -> pd.DataFrame:
        """Run full ensemble prediction over a bearing trajectory feature DataFrame."""
        if df_features.empty:
            return df_features.copy()

        df = df_features.copy()
        if "bearing_id" not in df.columns:
            df["bearing_id"] = "LiveBearing"
        if "snapshot_idx" not in df.columns:
            df["snapshot_idx"] = np.arange(len(df))
        if "condition_id" not in df.columns:
            df["condition_id"] = 1
        if "elapsed_sec" not in df.columns:
            df["elapsed_sec"] = df["snapshot_idx"].to_numpy(dtype=np.float64) * 10.0

        # Ensure causal temporal columns are present
        if "hv_rms_combined_ema_fast" not in df.columns:
            df = add_causal_temporal_features(df)

        X_scaled = self._prepare_matrix(df)
        groups = df["bearing_id"].to_numpy()

        model_preds: Dict[str, np.ndarray] = {}
        for name, model in self.classical_models.items():
            model_preds[name] = np.clip(model.predict(X_scaled), 0.0, 1.0)

        t_probs = None
        if self.temporal_net is not None:
            X_seq = torch.from_numpy(build_sequence_windows(X_scaled, groups, seq_len=self.seq_len))
            with torch.no_grad():
                hi_t, logits_t = self.temporal_net(X_seq)
                model_preds["temporal_cnn_gru"] = np.clip(hi_t.cpu().numpy(), 0.0, 1.0)
                t_probs = torch.softmax(logits_t, dim=-1).cpu().numpy()

        if self.res_mlp is not None:
            with torch.no_grad():
                hi_m = self.res_mlp(torch.from_numpy(X_scaled.astype(np.float32)))
                model_preds["res_mlp"] = np.clip(hi_m.cpu().numpy(), 0.0, 1.0)

        active_names = [m for m in self.ensemble_weights if m in model_preds]
        weights = np.array([self.ensemble_weights[m] for m in active_names], dtype=np.float64)
        weights /= np.sum(weights)

        pred_mat = np.column_stack([model_preds[m] for m in active_names])
        ens_hi = np.clip(pred_mat @ weights, 0.0, 1.0)
        ens_std = np.std(pred_mat, axis=1)

        if self.stage_classifier is not None:
            clf_probs = self.stage_classifier.predict_proba(X_scaled)
            stage_probs = 0.65 * clf_probs + 0.35 * t_probs if t_probs is not None else clf_probs
        elif t_probs is not None:
            stage_probs = t_probs
        else:
            stage_probs = np.full((len(df), 4), 0.25, dtype=np.float64)
        pred_stage = np.argmax(stage_probs, axis=1)

        pred_rul_sec = estimate_rul_seconds(
            ens_hi,
            df["elapsed_sec"].to_numpy(),
            df["condition_id"].to_numpy(),
            self.rul_config,
        )

        out = df.copy()
        for m_name, arr in model_preds.items():
            out[f"pred_hi_{m_name}"] = arr
        out["pred_hi"] = ens_hi
        out["pred_hi_pct"] = ens_hi * 100.0
        out["pred_std_pct"] = ens_std * 100.0
        out["pred_rul_sec"] = pred_rul_sec
        out["pred_rul_min"] = pred_rul_sec / 60.0
        out["pred_stage"] = pred_stage
        out["pred_stage_label"] = [STAGE_LABELS[int(s)] for s in pred_stage]
        for s_idx, s_name in STAGE_LABELS.items():
            out[f"prob_stage_{s_idx}"] = stage_probs[:, s_idx]
        return out

    def predict_online_snapshot(
        self,
        history_snapshots: Sequence[Tuple[np.ndarray, np.ndarray, float]],
        rpm: float = 1800.0,
        load_n: float = 4000.0,
        condition_id: Optional[int] = None,
        fs: float = ACC_SAMPLING_RATE_HZ,
    ) -> PredictionResult:
        """Predict health, RUL, and stage for the latest snapshot given causal history.

        `history_snapshots` is a chronological sequence of
        `(horiz_acc, vert_acc, elapsed_sec)` up to the current timestep.
        """
        if not history_snapshots:
            raise ValueError("history_snapshots must contain at least one snapshot.")

        if condition_id is None:
            if rpm >= 1725:
                condition_id = 1
            elif rpm >= 1575:
                condition_id = 2
            else:
                condition_id = 3

        # Only last max(seq_len, 24) + baseline are needed for causal inference;
        # when full history is short (< 300), compute causally on full history.
        rows = []
        for idx, (h_sig, v_sig, t_sec) in enumerate(history_snapshots):
            feats = extract_snapshot_features(h_sig, v_sig, rpm=rpm, load_n=load_n, fs=fs)
            feats["bearing_id"] = "LiveTwin"
            feats["condition_id"] = condition_id
            feats["snapshot_idx"] = idx
            feats["elapsed_sec"] = float(t_sec)
            rows.append(feats)

        df_hist = pd.DataFrame(rows)
        df_hist = add_causal_temporal_features(df_hist)
        pred_df = self.predict_feature_dataframe(df_hist)
        last = pred_df.iloc[-1]

        per_model = {}
        for m_name in ("hist_gbr", "random_forest", "extra_trees", "temporal_cnn_gru", "res_mlp"):
            col = f"pred_hi_{m_name}"
            if col in pred_df.columns:
                per_model[m_name] = round(float(last[col]) * 100.0, 2)

        stage_probs = {
            STAGE_LABELS[i]: round(float(last[f"prob_stage_{i}"]), 4) for i in range(4)
        }
        stage_id = int(last["pred_stage"])

        key_feats = {
            k: round(float(last[k]), 5)
            for k in (
                "h_rms",
                "v_rms",
                "hv_rms_combined",
                "h_kurtosis",
                "v_kurtosis",
                "h_crest",
                "v_crest",
                "h_env_rms",
                "h_spec_centroid",
                "h_env_BPFO_ratio",
                "h_env_BPFI_ratio",
                "h_env_BSF_ratio",
            )
            if k in pred_df.columns
        }

        return PredictionResult(
            health_index_pct=round(float(last["pred_hi_pct"]), 2),
            uncertainty_pct=round(float(last["pred_std_pct"]), 2),
            predicted_rul_sec=round(float(last["pred_rul_sec"]), 1),
            predicted_rul_min=round(float(last["pred_rul_min"]), 2),
            degradation_stage=stage_id,
            stage_label=STAGE_LABELS[stage_id],
            stage_probabilities=stage_probs,
            per_model_hi_pct=per_model,
            features=key_feats,
        )
