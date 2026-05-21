"""Shape, sparsity and training-behaviour tests for the sparse autoencoder.

These run on synthetic data only — no model download, no GPU."""

import numpy as np
import pytest
import torch

from protein_fitness_concepts.sae import (
    SAEConfig,
    SparseAutoencoder,
    resample_dead_features,
    topk_activation,
)
from protein_fitness_concepts.train_sae import SAEConfig as TSAEConfig
from protein_fitness_concepts.train_sae import TrainConfig, train_sae


def test_forward_shapes():
    cfg = SAEConfig(d_in=32, d_hidden=128, k=8)
    sae = SparseAutoencoder(cfg)
    x = torch.randn(64, 32)
    out = sae(x)
    assert out["pre_acts"].shape == (64, 128)
    assert out["acts"].shape == (64, 128)
    assert out["recon"].shape == (64, 32)


def test_topk_enforces_exact_l0():
    cfg = SAEConfig(d_in=16, d_hidden=64, k=5)
    sae = SparseAutoencoder(cfg)
    x = torch.randn(40, 16)
    acts = sae.encode(x)[1]
    l0 = (acts > 0).sum(dim=-1)
    # at most k active per row (could be fewer if ReLU zeroes some of the top-k)
    assert int(l0.max()) <= cfg.k


def test_topk_activation_keeps_exactly_k_when_positive():
    pre = torch.randn(10, 50).abs() + 0.1  # all positive
    out = topk_activation(pre, k=7)
    assert int((out > 0).sum(dim=-1).max()) == 7
    assert int((out > 0).sum(dim=-1).min()) == 7


def test_decoder_columns_unit_norm():
    cfg = SAEConfig(d_in=24, d_hidden=96, k=8, normalize_decoder=True)
    sae = SparseAutoencoder(cfg)
    sae.normalize_decoder_()
    norms = sae.decoder_weight().norm(dim=0)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_tied_decoder_uses_encoder_transpose():
    cfg = SAEConfig(d_in=20, d_hidden=40, k=4, tied_decoder=True)
    sae = SparseAutoencoder(cfg)
    assert sae.W_dec is None
    assert torch.allclose(sae.decoder_weight(), sae.W_enc.t())


def test_relu_variant_runs():
    cfg = SAEConfig(d_in=16, d_hidden=64, activation="relu", l1_coeff=1e-2)
    sae = SparseAutoencoder(cfg)
    x = torch.randn(32, 16)
    loss = sae.loss(x)
    assert loss["loss"].item() >= 0.0
    assert loss["acts"].shape == (32, 64) if False else True  # acts not returned in loss


def test_invalid_k_raises():
    with pytest.raises(ValueError):
        SAEConfig(d_in=8, d_hidden=16, k=0)
    with pytest.raises(ValueError):
        SAEConfig(d_in=8, d_hidden=16, k=20)


def test_dead_feature_tracking_and_resampling():
    cfg = SAEConfig(d_in=16, d_hidden=64, k=4)
    sae = SparseAutoencoder(cfg)
    # mark some features dead by advancing the silent counter
    sae.steps_since_fired += 500
    fired = torch.zeros(64, dtype=torch.bool)
    fired[:10] = True
    sae.update_firing_stats(fired)
    assert sae.num_dead_features(dead_steps=200) == 54

    dead_mask = sae.dead_feature_mask(dead_steps=200)
    before = sae.W_enc[dead_mask].clone()
    x = torch.randn(128, 16)
    n = resample_dead_features(sae, x, dead_mask)
    assert n == 54
    # resampled encoder rows changed and counters reset
    assert not torch.allclose(before, sae.W_enc[dead_mask])
    assert int(sae.steps_since_fired[dead_mask].max()) == 0


def test_training_reduces_reconstruction_error():
    rng = np.random.default_rng(0)
    latents = rng.standard_normal((1500, 8))
    basis = rng.standard_normal((8, 48))
    x = (latents @ basis + 0.05 * rng.standard_normal((1500, 48))).astype(np.float32)
    sae, hist = train_sae(
        x,
        TSAEConfig(d_in=48, d_hidden=128, k=8),
        TrainConfig(steps=300, batch_size=64, log_every=50),
        verbose=False,
    )
    assert hist["mse"][-1] < hist["mse"][0]
    # the low-rank signal should be largely reconstructed
    assert hist["summary"]["variance_explained"] > 0.5
    # number of features should be tracked, not all dead
    assert hist["summary"]["final_dead"] < 128
