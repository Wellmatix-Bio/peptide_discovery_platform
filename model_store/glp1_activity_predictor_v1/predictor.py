"""Loader/inference wrapper for the GLP-1 activity model: 71 leave-one-family-out models (MLP trunk + logistic regression) over ESM2-150M embeddings; see README.md."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from common.model_sync import sync_model_weights, weights_dir_for
from pipeline.feature_extractor import FeatureExtractor

CODE_DIR = Path(__file__).resolve().parent
MODEL_DIR = weights_dir_for(CODE_DIR)
WEIGHTS_FILE = "lofo_ensemble.pt"

ESM_DIM = 640
BN_EPS = 1e-5  # torch.nn.BatchNorm1d default, which the trunk was trained with
BATCH = 256  # sequences per pass: the ensemble holds one 128-d layer per member
AMINO_ACID_SET = set("ACDEFGHIKLMNPQRSTVWY")

# Training peptides (the 107 with a GLP-1 label): 5th-95th percentile 3-12.7 residues, shortest 3, longest 29.
TRAIN_LEN = {"min": 3, "p5": 3, "p95": 12.7, "max": 29}


def _validate_sequence(sequence: str) -> None:
    if not sequence:
        raise ValueError("sequence must be non-empty.")
    bad = sorted(set(sequence) - AMINO_ACID_SET)
    if bad:
        raise ValueError(f"sequence contains residues outside the 20 uppercase standard amino acids: {bad}")


def esm_mean_embeddings(sequences: list[str], feature_extractor: FeatureExtractor) -> np.ndarray:
    """Mean over residue positions of the last hidden layer with BOS/EOS excluded: this model's trained convention."""
    embeddings = feature_extractor.get_esm2_embedding_batch(sequences)
    return np.stack([e.hidden_states[1:-1].mean(axis=0) for e in embeddings])


def applicability(length: int) -> str:
    if TRAIN_LEN["p5"] <= length <= TRAIN_LEN["p95"]:
        return "in_domain"
    return "limited" if TRAIN_LEN["min"] <= length <= TRAIN_LEN["max"] else "out_of_domain"


def ensemble_logits(w: dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """(members, sequences) logits of the logistic-regression heads: each member scales the embedding with its own scaler, then Linear, BatchNorm (evaluation mode) and ReLU."""
    z = (x[None] - w["scaler_mean"][:, None]) / w["scaler_scale"][:, None]
    h = torch.einsum("fnd,fhd->fnh", z, w["linear_weight"]) + w["linear_bias"][:, None]
    h = (h - w["bn_mean"][:, None]) / torch.sqrt(w["bn_var"][:, None] + BN_EPS) * w["bn_weight"][:, None] + w["bn_bias"][:, None]
    return (torch.relu(h) * w["head_coef"][:, None]).sum(-1) + w["head_intercept"][:, None]


class Glp1ActivityPredictor:
    """Lazy-loaded ensemble of the leave-one-family-out models. Each member is trained without one peptide family; they are averaged, not selected."""

    version = "v1"

    def __init__(self, model_dir: Path = MODEL_DIR):
        self.model_dir = Path(model_dir)
        self.loaded = False

    def _load(self) -> None:
        if self.loaded:
            return
        sync_model_weights(CODE_DIR)
        self.weights = torch.load(self.model_dir / WEIGHTS_FILE, map_location="cpu", weights_only=True)
        self.n_models = int(self.weights["head_intercept"].shape[0])
        self.loaded = True

    @torch.no_grad()
    def predict_batch(self, sequences: list[str], feature_extractor: FeatureExtractor) -> list[dict]:
        """Per sequence: `p_glp1`, the mean over the members of each one's probability (not calibrated), `p_min` and `p_max` across them, and `n_models`."""
        if not sequences:
            return []
        for i, sequence in enumerate(sequences):
            try:
                _validate_sequence(sequence)
            except ValueError as exc:
                raise ValueError(f"sequence at index {i} invalid: {exc}") from exc
        self._load()
        x = torch.tensor(esm_mean_embeddings(sequences, feature_extractor), dtype=torch.float32)
        if x.shape[1] != ESM_DIM:
            raise ValueError(f"expects {ESM_DIM}-d embeddings, got {x.shape[1]}.")
        p = torch.cat([torch.sigmoid(ensemble_logits(self.weights, x[i : i + BATCH])) for i in range(0, len(x), BATCH)], dim=1)  # (members, sequences)
        return [{"p_glp1": float(p[:, i].mean()), "p_min": float(p[:, i].min()), "p_max": float(p[:, i].max()), "n_models": self.n_models} for i in range(len(sequences))]

    def predict_proba_batch(self, sequences: list[str], feature_extractor: FeatureExtractor) -> list[float]:
        return [r["p_glp1"] for r in self.predict_batch(sequences, feature_extractor)]

    def predict_proba(self, sequence: str, feature_extractor: FeatureExtractor) -> float:
        return self.predict_proba_batch([sequence], feature_extractor)[0]
