"""Smoke tests for ts_shap.metrics."""

import numpy as np
import pytest

from ts_shap.metrics import (
    bce_loss,
    perturbation_ratio,
    sequence_ratio,
    deletion_auc,
    faithfulness_cosine,
    aggregate_scores,
)

RNG = np.random.default_rng(7)
N, T, F = 20, 12, 3

X = RNG.standard_normal((N, T, F)).astype(np.float32)
y_bin = RNG.integers(0, 2, size=N).astype(float)
phi = RNG.standard_normal((N, T, F)).astype(np.float32)


def predict_fn(X_batch):
    return np.clip(np.mean(X_batch, axis=(1, 2)) * 0.3 + 0.5, 0.01, 0.99)


# ---------------------------------------------------------------------------
# bce_loss
# ---------------------------------------------------------------------------

def test_bce_loss_perfect():
    y = np.array([1.0, 0.0, 1.0])
    p = np.array([0.999, 0.001, 0.999])
    assert bce_loss(y, p) < 0.01


def test_bce_loss_random():
    loss = bce_loss(y_bin, predict_fn(X))
    assert np.isfinite(loss)
    assert loss > 0


# ---------------------------------------------------------------------------
# perturbation_ratio
# ---------------------------------------------------------------------------

def test_perturbation_ratio_returns_finite():
    ratio = perturbation_ratio(X, y_bin, phi, predict_fn, top_p=0.9, task="classification")
    assert np.isfinite(ratio) or np.isnan(ratio)   # NaN allowed when loss ≈ 0


def test_perturbation_ratio_regression():
    y_reg = RNG.standard_normal(N)
    ratio = perturbation_ratio(X, y_reg, phi, predict_fn, top_p=0.9, task="regression")
    assert np.isfinite(ratio) or np.isnan(ratio)


# ---------------------------------------------------------------------------
# sequence_ratio
# ---------------------------------------------------------------------------

def test_sequence_ratio_returns_finite():
    ratio = sequence_ratio(X, y_bin, phi, predict_fn, top_p=0.9, task="classification")
    assert np.isfinite(ratio) or np.isnan(ratio)


# ---------------------------------------------------------------------------
# deletion_auc
# ---------------------------------------------------------------------------

def test_deletion_auc_shape():
    auc, fracs, losses = deletion_auc(X, y_bin, phi, predict_fn, task="classification", n_steps=5)
    assert fracs.shape == (5,)
    assert losses.shape == (5,)
    assert np.isfinite(auc)


def test_deletion_auc_with_background():
    bg = X.mean(axis=0)
    auc, _, _ = deletion_auc(X, y_bin, phi, predict_fn, task="classification",
                              n_steps=5, background=bg)
    assert np.isfinite(auc)


# ---------------------------------------------------------------------------
# faithfulness_cosine
# ---------------------------------------------------------------------------

def test_faithfulness_cosine_none():
    result = faithfulness_cosine(phi, None)
    assert np.isnan(result)


def test_faithfulness_cosine_identical():
    result = faithfulness_cosine(phi, phi)
    assert abs(result - 1.0) < 1e-5


def test_faithfulness_cosine_orthogonal():
    phi_a = np.zeros((N, T, F))
    phi_b = np.zeros((N, T, F))
    phi_a[:, :, 0] = 1.0
    phi_b[:, :, 1] = 1.0
    result = faithfulness_cosine(phi_a, phi_b)
    assert abs(result) < 1e-5


# ---------------------------------------------------------------------------
# aggregate_scores
# ---------------------------------------------------------------------------

def test_aggregate_scores_1d():
    scores = np.array([1.0, 2.0, np.nan, 4.0])
    mean, stderr, n = aggregate_scores(scores)
    assert n == 3
    assert abs(float(mean) - (1 + 2 + 4) / 3) < 1e-6


def test_aggregate_scores_2d():
    scores = np.array([[1.0, 2.0], [3.0, 4.0], [np.nan, 1.0]])
    mean, stderr, n = aggregate_scores(scores)
    assert n == 2   # row with NaN dropped
    assert mean.shape == (2,)
