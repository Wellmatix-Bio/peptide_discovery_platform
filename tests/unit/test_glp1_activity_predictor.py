# Unit tests for glp1_activity_predictor_v1: the real weights with a fake embedder, so no ESM is loaded.

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from model_store.glp1_activity_predictor_v1 import Glp1ActivityPredictor
from model_store.glp1_activity_predictor_v1 import predictor as mod

HAVE_WEIGHTS = (mod.MODEL_DIR / mod.WEIGHTS_FILE).exists()
needs_weights = pytest.mark.skipif(not HAVE_WEIGHTS, reason="glp1_activity_predictor_v1 weights not present locally")


class FakeExtractor:
    """Deterministic per-sequence embeddings: BOS + residues + EOS rows of 640 numbers."""

    def get_esm2_embedding_batch(self, sequences):
        out = []
        for s in sequences:
            rng = np.random.default_rng(int(hashlib.sha256(s.encode()).hexdigest()[:8], 16))
            out.append(SimpleNamespace(hidden_states=rng.normal(size=(len(s) + 2, mod.ESM_DIM)).astype(np.float32)))
        return out


SEQS = ["GW", "HAEGTFTSDV", "KA", "HAEGTFTSDVSSYLEGQAAKEFIAWLVKGRG", "LKPTVAGHKL"]


@pytest.fixture(autouse=True)
def no_download(monkeypatch):
    monkeypatch.setattr(mod, "sync_model_weights", lambda code_dir: mod.MODEL_DIR)


def test_the_ensemble_formula_on_two_small_members():
    f, n, d, h = 2, 3, 4, 3
    rng = np.random.default_rng(1)
    w = {k: torch.tensor(rng.normal(size=s), dtype=torch.float32) for k, s in {
        "scaler_mean": (f, d), "linear_weight": (f, h, d), "linear_bias": (f, h), "bn_weight": (f, h), "bn_bias": (f, h), "bn_mean": (f, h), "head_coef": (f, h), "head_intercept": (f,)}.items()}
    w["scaler_scale"] = torch.tensor(rng.uniform(0.5, 2, size=(f, d)), dtype=torch.float32)
    w["bn_var"] = torch.tensor(rng.uniform(0.5, 2, size=(f, h)), dtype=torch.float32)
    x = torch.tensor(rng.normal(size=(n, d)), dtype=torch.float32)
    got = mod.ensemble_logits(w, x).numpy()
    for m in range(f):
        z = (x.numpy() - w["scaler_mean"][m].numpy()) / w["scaler_scale"][m].numpy()
        a = z @ w["linear_weight"][m].numpy().T + w["linear_bias"][m].numpy()
        a = (a - w["bn_mean"][m].numpy()) / np.sqrt(w["bn_var"][m].numpy() + mod.BN_EPS) * w["bn_weight"][m].numpy() + w["bn_bias"][m].numpy()
        assert np.allclose(got[m], np.maximum(a, 0) @ w["head_coef"][m].numpy() + w["head_intercept"][m].numpy(), atol=1e-5)


def test_applicability_follows_the_training_lengths():
    assert [mod.applicability(n) for n in (1, 2, 3, 12, 13, 29, 30)] == ["out_of_domain", "out_of_domain", "in_domain", "in_domain", "limited", "limited", "out_of_domain"]


@needs_weights
def test_one_probability_per_sequence_with_the_spread_over_the_members():
    out = Glp1ActivityPredictor().predict_batch(SEQS, FakeExtractor())
    assert len(out) == len(SEQS)
    for r in out:
        assert 0.0 <= r["p_min"] <= r["p_glp1"] <= r["p_max"] <= 1.0
        assert r["n_models"] == 71


@needs_weights
def test_a_sequence_scores_the_same_alone_in_a_batch_and_across_chunks(monkeypatch):
    pred = Glp1ActivityPredictor()
    alone = [pred.predict_proba(s, FakeExtractor()) for s in SEQS]
    assert pred.predict_proba_batch(SEQS, FakeExtractor()) == pytest.approx(alone, abs=1e-6)
    monkeypatch.setattr(mod, "BATCH", 2)
    assert pred.predict_proba_batch(SEQS, FakeExtractor()) == pytest.approx(alone, abs=1e-6)
    assert pred.predict_proba_batch(SEQS, FakeExtractor()) == pred.predict_proba_batch(SEQS, FakeExtractor())


@needs_weights
def test_a_different_sequence_gives_a_different_score():
    a, b = Glp1ActivityPredictor().predict_proba_batch(["GW", "KA"], FakeExtractor())
    assert a != b


def test_an_empty_batch_and_a_bad_sequence():
    pred = Glp1ActivityPredictor()
    assert pred.predict_batch([], FakeExtractor()) == []
    with pytest.raises(ValueError, match="index 1 invalid"):
        pred.predict_batch(["GW", "AXB"], FakeExtractor())
    with pytest.raises(ValueError, match="non-empty"):
        pred.predict_batch([""], FakeExtractor())
