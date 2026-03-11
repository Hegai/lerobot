#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download


def resolve_hf_path(path: str | Path) -> Path:
    """Resolve hf://datasets/... paths to local cache paths."""
    path_str = str(path)
    if path_str.startswith("hf://datasets/"):
        parts = path_str.replace("hf://datasets/", "").split("/")
        repo_id = "/".join(parts[:2])
        filename = "/".join(parts[2:])
        return Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset"))
    return Path(path)


class AdvantageWeights:
    """Compute per-sample training weights from precomputed advantage values.

    Expected input contains at least:
    - `dataset_index`: global dataset frame index
    - one value column: `interpolated_advantage` (preferred), `predicted_value`, or `advantage`
    """

    def __init__(
        self,
        advantage_path: str | Path,
        value_column: str | None = None,
        scale: float = 1.0,
        epsilon: float = 1e-6,
        fallback_weight: float = 1.0,
        max_weight: float = 100.0,
        device: torch.device | None = None,
    ):
        self.advantage_path = resolve_hf_path(advantage_path)
        self.value_column = value_column
        self.scale = scale
        self.epsilon = epsilon
        self.fallback_weight = fallback_weight
        self.max_weight = max_weight
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.adv_lookup: dict[int, float] = {}
        self._load_advantages()
        self._compute_stats()

    def _read_advantage_frame(self, path: Path) -> pd.DataFrame:
        if path.suffix == ".parquet":
            return pd.read_parquet(path)
        if path.suffix == ".csv":
            return pd.read_csv(path)
        raise ValueError(f"Unsupported advantage file extension: {path}")

    def _detect_value_column(self, columns: list[str]) -> str:
        if self.value_column is not None:
            if self.value_column not in columns:
                raise ValueError(
                    f"Requested value column '{self.value_column}' not found in advantage data. "
                    f"Available columns: {columns}"
                )
            return self.value_column

        for candidate in ["interpolated_advantage", "predicted_value", "advantage"]:
            if candidate in columns:
                return candidate

        raise ValueError(
            "Could not detect advantage value column. Expected one of: "
            "interpolated_advantage, predicted_value, advantage"
        )

    def _load_advantages(self):
        logging.info(f"Loading advantage values from {self.advantage_path}")

        if self.advantage_path.is_dir():
            files = sorted(self.advantage_path.glob("*.csv")) + sorted(self.advantage_path.glob("*.parquet"))
            if not files:
                raise FileNotFoundError(f"No advantage files found in {self.advantage_path}")
            frames = [self._read_advantage_frame(file) for file in files]
            df = pd.concat(frames, ignore_index=True)
        elif self.advantage_path.is_file():
            df = self._read_advantage_frame(self.advantage_path)
        else:
            raise FileNotFoundError(f"Advantage path not found: {self.advantage_path}")

        if "dataset_index" not in df.columns:
            raise ValueError("Advantage data must include a 'dataset_index' column")

        value_col = self._detect_value_column(list(df.columns))
        self.value_column = value_col

        clean_df = df[["dataset_index", value_col]].dropna()
        for _, row in clean_df.iterrows():
            self.adv_lookup[int(row["dataset_index"])] = float(row[value_col])

        logging.info(f"Loaded {len(self.adv_lookup)} advantage values using column '{self.value_column}'")

    def _compute_stats(self):
        if not self.adv_lookup:
            self.adv_mean = 0.0
            self.adv_std = 1.0
            return

        values = np.array(list(self.adv_lookup.values()), dtype=np.float32)
        self.adv_mean = float(values.mean())
        self.adv_std = float(max(values.std(), self.epsilon))
        logging.info(
            f"Advantage stats: mean={self.adv_mean:.4f}, std={self.adv_std:.4f}, scale={self.scale}"
        )

    def compute_batch_weights(self, batch: dict) -> tuple[torch.Tensor, dict]:
        indices = batch.get("index")
        if indices is None:
            logging.warning("Advantage weighting: Batch missing 'index', using uniform weights")
            batch_size = self._get_batch_size(batch)
            return torch.ones(batch_size, device=self.device), {"raw_mean_weight": 1.0}

        if isinstance(indices, torch.Tensor):
            indices = indices.cpu().numpy().tolist()
        elif isinstance(indices, np.ndarray):
            indices = indices.tolist()

        weights = []
        missing = 0
        for idx in indices:
            idx = int(idx)
            advantage = self.adv_lookup.get(idx)
            if advantage is None:
                weights.append(self.fallback_weight)
                missing += 1
                continue

            # Standardize advantages globally for stable weighting across datasets.
            z = (advantage - self.adv_mean) / (self.adv_std + self.epsilon)
            w = float(np.exp(self.scale * z))
            w = min(w, self.max_weight)
            weights.append(w)

        weights = np.asarray(weights, dtype=np.float32)
        raw_mean_weight = float(np.mean(weights)) if len(weights) > 0 else 1.0
        num_zero_weight = int(np.sum(weights == 0.0))
        batch_stats = {
            "raw_mean_weight": raw_mean_weight,
            "num_zero_weight": num_zero_weight,
            "num_missing_advantage": int(missing),
        }

        weights_t = torch.tensor(weights, device=self.device, dtype=torch.float32)
        weight_sum = weights_t.sum() + self.epsilon
        batch_size = len(weights_t)
        weights_t = weights_t * batch_size / weight_sum

        return weights_t, batch_stats

    def _get_batch_size(self, batch: dict) -> int:
        for key in ["action", "index"]:
            if key in batch:
                val = batch[key]
                if isinstance(val, (torch.Tensor, np.ndarray)):
                    return int(val.shape[0])
        return 1

    def get_stats(self) -> dict:
        return {
            "num_frames": len(self.adv_lookup),
            "adv_mean": self.adv_mean,
            "adv_std": self.adv_std,
            "scale": self.scale,
            "value_column": self.value_column,
            "max_weight": self.max_weight,
        }
