"""Smoke tests for ts_shap.explainer."""

import numpy as np
import pytest

from ts_shap import (
    TimeSeriesSHAPExplainer,
    UniformSegmentation,
    PELTSegmentation,
    WindowExplanation,
    FeatureExplanation,
    GlobalExplanation,
    AdaptiveGlobalExplanation,
    expand_to_timesteps,
)

T, F = 24, 3
N_BG = 8
RNG = np.random.default_rng(42)
X_BG = RNG.standard_normal((N_BG, T, F)).astype(np.float32)
TS = RNG.standard_normal((T, F)).astype(np.float32)

# Trivial predict_fn: mean over time and features
def predict_fn(X):
    return np.mean(X, axis=(1, 2))


def _make_explainer(n_perturbations=64):
    return TimeSeriesSHAPExplainer(
        predict_fn=predict_fn,
        n_perturbations=n_perturbations,
        background_dataset=X_BG,
        random_state=0,
    )


def _uniform_bounds():
    return UniformSegmentation(window_size=6).segment(TS)


# ---------------------------------------------------------------------------
# explain_instance
# ---------------------------------------------------------------------------

def test_explain_instance_window_mode():
    exp = _make_explainer().explain_instance(TS, _uniform_bounds(), mode="window")
    assert isinstance(exp, WindowExplanation)
    assert exp.shap_values.shape == (len(_uniform_bounds()),)
    assert np.isfinite(exp.shap_values).all()


def test_explain_instance_feature_mode():
    exp = _make_explainer().explain_instance(TS, _uniform_bounds(), mode="feature")
    assert isinstance(exp, FeatureExplanation)
    assert exp.shap_values.shape == (len(_uniform_bounds()), F)
    assert np.isfinite(exp.shap_values).all()


def test_explain_instance_variable_boundaries():
    bounds = [(0, 5), (5, 14), (14, 24)]
    exp = _make_explainer().explain_instance(TS, bounds, mode="feature")
    assert exp.shap_values.shape == (3, F)


# ---------------------------------------------------------------------------
# expand_to_timesteps
# ---------------------------------------------------------------------------

def test_expand_to_timesteps_from_explanation():
    exp = _make_explainer().explain_instance(TS, _uniform_bounds(), mode="feature")
    phi_ts = expand_to_timesteps(exp)
    assert phi_ts.shape == (T, F)
    assert np.isfinite(phi_ts).all()


def test_expand_to_timesteps_from_array():
    bounds = [(0, 8), (8, 16), (16, 24)]
    M = len(bounds)
    phi = RNG.standard_normal((M, F))
    phi_ts = expand_to_timesteps(phi, boundaries=bounds, T=T)
    assert phi_ts.shape == (T, F)
    # Values within each window should equal phi[w] / window_length
    for w, (s, e) in enumerate(bounds):
        expected = np.tile(phi[w] / (e - s), (e - s, 1))
        np.testing.assert_allclose(phi_ts[s:e], expected, rtol=1e-6)


def test_expand_to_timesteps_array_requires_boundaries():
    phi = RNG.standard_normal((3, F))
    with pytest.raises(ValueError):
        expand_to_timesteps(phi, T=T)   # missing boundaries


# ---------------------------------------------------------------------------
# explain_global
# ---------------------------------------------------------------------------

def test_explain_global_feature_mode():
    dataset = RNG.standard_normal((20, T, F)).astype(np.float32)
    bounds = UniformSegmentation(window_size=6).segment(dataset[0])
    explainer = TimeSeriesSHAPExplainer(
        predict_fn=predict_fn,
        n_perturbations=64,
        background_dataset=X_BG,
        instances_per_window=3,
        random_state=0,
    )
    exp = explainer.explain_global(dataset, bounds, mode="feature")
    assert isinstance(exp, GlobalExplanation)
    assert exp.global_shap.shape == (len(bounds), F)


# ---------------------------------------------------------------------------
# explain_global_adaptive
# ---------------------------------------------------------------------------

def test_explain_global_adaptive():
    pytest.importorskip("ruptures")
    dataset = RNG.standard_normal((15, T, F)).astype(np.float32)
    seg_fn = PELTSegmentation(model="l2", pen=0.5, min_size=3).segment
    result = _make_explainer().explain_global_adaptive(
        dataset, seg_fn, n_instances=5, verbose=False
    )
    assert isinstance(result, AdaptiveGlobalExplanation)
    assert result.phi_timestep.shape == (5, T, F)
    assert result.global_mean.shape == (T, F)
    assert result.feature_mean.shape == (F,)
    assert np.isfinite(result.phi_timestep).all()
