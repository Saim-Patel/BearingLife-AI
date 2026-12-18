"""ML and PyTorch Deep Learning model architectures for BearingLife AI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)


def build_sequence_windows(
    X: np.ndarray,
    group_ids: np.ndarray,
    seq_len: int = 16,
) -> np.ndarray:
    """Build strictly causal sliding windows of shape (N, seq_len, F) per bearing.

    For timesteps t < seq_len - 1 within a bearing, the first observation of that
    bearing is edge-padded causally so no future timestep is ever accessed.
    """
    n_samples, n_features = X.shape
    windows = np.empty((n_samples, seq_len, n_features), dtype=np.float32)

    # Identify contiguous bearing segments
    start = 0
    while start < n_samples:
        gid = group_ids[start]
        end = start + 1
        while end < n_samples and group_ids[end] == gid:
            end += 1

        seg = X[start:end].astype(np.float32)
        seg_len = seg.shape[0]
        for local_i in range(seg_len):
            left = local_i - seq_len + 1
            if left >= 0:
                windows[start + local_i] = seg[left : local_i + 1]
            else:
                pad_count = -left
                pad_block = np.repeat(seg[0:1], pad_count, axis=0)
                windows[start + local_i] = np.vstack([pad_block, seg[: local_i + 1]])
        start = end

    return windows


class BearingTemporalNet(nn.Module):
    """Causal 1D-CNN + GRU + Temporal Attention network for HI & Stage prediction."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_stages: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        # Multi-scale temporal feature extractor over sequence (B, C, T)
        self.conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=2, dilation=2)
        self.conv_norm = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.attn_score = nn.Linear(hidden_dim, 1)

        self.hi_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )
        self.stage_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_stages),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass on sequence tensor (batch, seq_len, input_dim)."""
        h = self.input_proj(x)
        # Conv1d expects (B, C, T)
        hc = h.transpose(1, 2)
        c1 = self.act(self.conv1(hc))
        c2 = self.act(self.conv2(c1))
        c_out = self.conv_norm((hc + c1 + c2).transpose(1, 2))
        c_out = self.drop(c_out)

        gru_out, _ = self.gru(c_out)
        attn_weights = torch.softmax(self.attn_score(gru_out), dim=1)
        attn_ctx = torch.sum(attn_weights * gru_out, dim=1)
        last_hidden = gru_out[:, -1, :]
        fused = torch.cat([last_hidden, attn_ctx], dim=-1)

        hi_pred = self.hi_head(fused).squeeze(-1)
        stage_logits = self.stage_head(fused)
        return hi_pred, stage_logits


class BearingResMLP(nn.Module):
    """Snapshot-level Deep Residual MLP for bearing Health Index regression."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.in_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.act = nn.GELU()
        self.out_layer = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_layer(x)
        h = self.act(h + self.block1(h))
        h = self.act(h + self.block2(h))
        return self.out_layer(h).squeeze(-1)


def create_classical_regressors(random_state: int = 42) -> Dict[str, object]:
    """Instantiate tuned classical ML regressors with compact disk footprint."""
    return {
        "hist_gbr": HistGradientBoostingRegressor(
            max_iter=280,
            learning_rate=0.04,
            max_depth=5,
            min_samples_leaf=25,
            l2_regularization=2.0,
            random_state=random_state,
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=120,
            max_depth=12,
            min_samples_leaf=8,
            max_features=0.6,
            n_jobs=-1,
            random_state=random_state,
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=120,
            max_depth=14,
            min_samples_leaf=6,
            max_features=0.65,
            n_jobs=-1,
            random_state=random_state,
        ),
    }


def create_stage_classifier(random_state: int = 42) -> ExtraTreesClassifier:
    """Instantiate compact 4-stage degradation classifier."""
    return ExtraTreesClassifier(
        n_estimators=120,
        max_depth=14,
        min_samples_leaf=6,
        class_weight="balanced",
        n_jobs=-1,
        random_state=random_state,
    )


@dataclass
class RULConversionConfig:
    """Condition-aware life duration priors learned strictly from training bearings."""

    condition_mean_life_sec: Dict[int, float]
    global_mean_life_sec: float


def estimate_rul_seconds(
    hi_pred: np.ndarray,
    elapsed_sec: np.ndarray,
    condition_ids: np.ndarray,
    rul_config: RULConversionConfig,
) -> np.ndarray:
    """Convert predicted Health Index [0, 1] and elapsed time into RUL (seconds).

    Combines condition-specific life priors with observed trajectory progression
    once meaningful degradation has started (HI < 0.85), avoiding early-life blowup.
    """
    hi = np.clip(np.asarray(hi_pred, dtype=np.float64), 0.0, 1.0)
    elapsed = np.maximum(np.asarray(elapsed_sec, dtype=np.float64), 0.0)
    conds = np.asarray(condition_ids, dtype=int)

    prior_total_life = np.array(
        [
            rul_config.condition_mean_life_sec.get(int(c), rul_config.global_mean_life_sec)
            for c in conds
        ],
        dtype=np.float64,
    )

    prior_rul = np.maximum(0.0, prior_total_life * hi)
    # Trajectory-implied RUL: elapsed * (HI / (1 - HI)), damped when degradation is tiny
    degraded_frac = np.clip(1.0 - hi, 0.08, 1.0)
    implied_rul = elapsed * (hi / degraded_frac)

    # Smooth trust weight in trajectory-implied RUL as bearing degrades past 15%
    w_traj = np.clip((0.88 - hi) / 0.55, 0.0, 0.75)
    # Only trust implied RUL after at least 300s of elapsed operation
    time_ramp = np.clip(elapsed / 600.0, 0.0, 1.0)
    w = w_traj * time_ramp

    blended_rul = (1.0 - w) * prior_rul + w * implied_rul
    return np.maximum(0.0, blended_rul)
