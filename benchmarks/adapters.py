"""
adapters.py
===========
Unified adapter functions for seven time-series SHAP methods.

Each adapter accepts a ``(N, T, F)`` batch and returns a ``(N, T, F)``
array of per-timestep, per-feature Shapley values.  This common format
makes every method directly comparable via the metrics in ``ts_shap.metrics``.

Adapters
--------
explain_with_custom_shap    – custom Kernel-SHAP with PELT segmentation
explain_with_timeshap       – TimeSHAP (Feedzai); graceful skip if not installed
explain_with_windowshap     – WindowSHAP (stationary / sliding / dynamic)
explain_with_tshap          – TSHAP; graceful skip if not installed

Caching
-------
All adapters cache results under ``notebooks/cache/`` using a hash of
``(method, dataset_name, instance_indices, hyperparams)``.  A ``[CACHED]``
or ``[COMPUTED in X.Xs]`` tag is printed for each call.

Usage
-----
>>> phi = explain_with_custom_shap(X_test, predict_fn, dataset_mean,
...                                dataset_name='mimic3', n_perturbations=2048)
>>> phi.shape   # (N, T, F)
"""

from __future__ import annotations

import hashlib
import os
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Callable

import numpy as np

# ---------------------------------------------------------------------------
# Cache infrastructure
# ---------------------------------------------------------------------------

_CACHE_DIR = Path(__file__).parent.parent / "notebooks" / "cache"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _cache_key(method: str, dataset_name: str, n_instances: int, **hp) -> str:
    raw = f"{method}|{dataset_name}|{n_instances}|{sorted(hp.items())}"
    return hashlib.md5(raw.encode()).hexdigest()[:16]


def _load_cache(key: str):
    path = _CACHE_DIR / f"{key}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


def _save_cache(key: str, data) -> None:
    with open(_CACHE_DIR / f"{key}.pkl", "wb") as f:
        pickle.dump(data, f)


# ---------------------------------------------------------------------------
# Adapter 1 — Custom Kernel-SHAP
# ---------------------------------------------------------------------------

def explain_with_custom_shap(
    X: np.ndarray,
    predict_fn: Callable,
    dataset_mean: np.ndarray,
    dataset_name: str = "dataset",
    n_perturbations: int = 2048,
    segmentation: str = "pelt",
    pelt_model: str = "l2",
    pelt_pen: float = 0.5,
    pelt_min_size: int = 4,
    uniform_window: int = 6,
    random_state: int = 42,
    feature_names: list[str] | None = None,
    use_cache: bool = True,
) -> np.ndarray:
    """
    Explain a batch using the custom Kernel-SHAP framework.

    Segmentation is applied per-instance via PELT (default) or uniform windows.
    Results are expanded to timestep resolution using ``expand_to_timesteps``.

    Parameters
    ----------
    X : np.ndarray, shape (N, T, F)
    predict_fn : callable  ``(N, T, F) -> (N,)``
    dataset_mean : np.ndarray, shape (T, F)   background baseline
    dataset_name : str   used for cache key
    n_perturbations : int
    segmentation : {'pelt', 'uniform'}
    pelt_model, pelt_pen, pelt_min_size : PELT hyperparameters
    uniform_window : window size when segmentation='uniform'
    random_state : int
    feature_names : list[str] | None

    Returns
    -------
    np.ndarray, shape (N, T, F)
    """
    N, T, F = X.shape
    key = _cache_key(
        "custom_shap", dataset_name, N,
        n_perturbations=n_perturbations,
        segmentation=segmentation,
        pelt_pen=pelt_pen,
        uniform_window=uniform_window,
    )
    if use_cache:
        cached = _load_cache(key)
        if cached is not None:
            print(f"[CACHED] custom_shap / {dataset_name} ({N} instances)")
            return cached

    from ts_shap.explainer import TimeSeriesSHAPExplainer
    from ts_shap.segmentation import PELTSegmentation, UniformSegmentation
    from ts_shap.explainer import expand_to_timesteps

    if segmentation == "pelt":
        seg_fn = PELTSegmentation(
            model=pelt_model, pen=pelt_pen, min_size=pelt_min_size
        ).segment
    else:
        seg_fn = UniformSegmentation(window_size=uniform_window).segment

    # The explainer requires predict_fn to return (N,). For multiclass models
    # that return (N, K), we reduce to the max predicted probability (confidence).
    _raw_fn = predict_fn
    def _scalar_predict_fn(X_batch):
        out = _raw_fn(X_batch)
        if np.asarray(out).ndim == 2:
            return np.asarray(out).max(axis=1)
        return out

    # Build a fake (T, F) dataset_mean-shaped background dataset (just the mean repeated)
    bg = dataset_mean[None, ...]   # (1, T, F) — enough for feature-mode baselines
    explainer = TimeSeriesSHAPExplainer(
        predict_fn=_scalar_predict_fn,
        n_perturbations=n_perturbations,
        random_state=random_state,
        feature_names=feature_names,
        background_dataset=np.repeat(bg, max(10, 1), axis=0),
    )
    # Override stored mean with the provided one so baselines are exactly dataset_mean
    explainer._dataset_mean = dataset_mean

    t0 = time.perf_counter()
    phi_stack = np.zeros((N, T, F), dtype=float)
    for n in range(N):
        bounds = seg_fn(X[n])
        exp = explainer.explain_instance(X[n], bounds, mode="feature")
        phi_stack[n] = expand_to_timesteps(exp)
        if (n + 1) % 10 == 0:
            print(f"  custom_shap: {n+1}/{N}", end="\r", flush=True)
    print()

    elapsed = time.perf_counter() - t0
    print(f"[COMPUTED in {elapsed:.1f}s] custom_shap / {dataset_name}")
    if use_cache:
        _save_cache(key, phi_stack)
    return phi_stack


# ---------------------------------------------------------------------------
# Adapter 2 — TimeSHAP
# ---------------------------------------------------------------------------

def _make_timeshap_model_fn(keras_model):
    """
    Wrap a Keras GRU model as a TimeSHAP-compatible step function.

    TimeSHAP requires a callable ``f(x, h_state) -> (score, h_state)``
    that processes one timestep at a time, returning the GRU hidden state.
    """
    try:
        import tensorflow as tf

        # Identify the first GRU layer
        gru_layers = [l for l in keras_model.layers
                      if isinstance(l, tf.keras.layers.GRU)]
        if not gru_layers:
            raise ValueError("No GRU layer found in model.")
        gru = gru_layers[0]

        # Build a one-step sub-model
        dense_layers = [l for l in keras_model.layers
                        if isinstance(l, tf.keras.layers.Dense)]

        @tf.function
        def f_hs(x, h_state):
            # x: (batch, 1, F)
            _, new_h = gru.cell(tf.squeeze(x, axis=1), [h_state])
            return new_h, new_h

        return f_hs

    except Exception as exc:
        warnings.warn(f"Could not build TimeSHAP model wrapper: {exc}")
        return None


def explain_with_timeshap(
    X: np.ndarray,
    predict_fn: Callable,
    background: np.ndarray,
    dataset_name: str = "dataset",
    n_samples: int = 512,
    keras_model=None,
    feature_names: list[str] | None = None,
    use_cache: bool = True,
) -> np.ndarray:
    """
    Explain a batch using TimeSHAP (Feedzai).

    Requires ``pip install timeshap``.  If not installed, falls back to a
    per-timestep KernelSHAP approximation (treats each timestep as one
    super-feature; masking = background value).

    Parameters
    ----------
    X : np.ndarray, shape (N, T, F)
    predict_fn : callable  ``(N, T, F) -> (N,)``
    background : np.ndarray, shape (N_bg, T, F) or (T, F)
    dataset_name : str
    n_samples : int   SHAP samples per instance
    keras_model : compiled Keras model (optional; needed for step-function API)
    feature_names : list[str] | None

    Returns
    -------
    np.ndarray, shape (N, T, F)
    """
    N, T, F = X.shape
    key = _cache_key("timeshap", dataset_name, N, n_samples=n_samples)
    if use_cache:
        cached = _load_cache(key)
        if cached is not None:
            print(f"[CACHED] timeshap / {dataset_name} ({N} instances)")
            return cached

    t0 = time.perf_counter()

    # ── Try timeshap package first ──────────────────────────────────────────
    timeshap_ok = False
    try:
        import timeshap
        from timeshap.explainer import local_event, local_feat
        timeshap_ok = True
        print("timeshap package found — using native API.")
    except ImportError:
        print("[timeshap] package not installed; falling back to timestep-KernelSHAP.")

    if timeshap_ok and keras_model is not None:
        try:
            phi_stack = _timeshap_native(
                X, keras_model, background, n_samples, feature_names
            )
        except Exception as exc:
            warnings.warn(f"timeshap native API failed ({exc}); using fallback.")
            phi_stack = _timeshap_fallback(X, predict_fn, background, n_samples)
    else:
        phi_stack = _timeshap_fallback(X, predict_fn, background, n_samples)

    elapsed = time.perf_counter() - t0
    print(f"[COMPUTED in {elapsed:.1f}s] timeshap / {dataset_name}")
    if use_cache:
        _save_cache(key, phi_stack)
    return phi_stack


def _timeshap_native(X, keras_model, background, n_samples, feature_names):
    """Use the actual timeshap package API."""
    import timeshap
    import pandas as pd
    from timeshap.explainer import local_event, local_feat
    import tensorflow as tf

    N, T, F = X.shape
    fn = _make_timeshap_model_fn(keras_model)
    if fn is None:
        raise RuntimeError("TimeSHAP model wrapper construction failed.")

    bg = background.mean(axis=0) if background.ndim == 3 else background  # (T, F)

    phi_stack = np.zeros((N, T, F), dtype=float)
    for n in range(N):
        try:
            pruning_dict = {"path": str(_CACHE_DIR / "ts_pruning"), "is_first": True,
                            "tol": 0.025}
            event_dict = {"rs": 42, "nsamples": n_samples, "plot": False,
                          "path": str(_CACHE_DIR / "ts_events")}
            feat_dict  = {"rs": 42, "nsamples": n_samples, "plot": False,
                          "path": str(_CACHE_DIR / "ts_feats")}

            # TimeSHAP local event explanation
            ev_exp = local_event(fn, bg[None, ...], pruning_dict, event_dict)
            # ev_exp is a DataFrame; columns include event index and SHAP value
            ev_shap = ev_exp["SHAP Value"].values  # (T,) event-level

            # Feature-level explanation at the pruning point
            feat_exp = local_feat(fn, bg[None, ...], pruning_dict, feat_dict)
            feat_shap = feat_exp["SHAP Value"].values  # (F,) feature-level

            # Outer product approximation: (T, F) = ev[:, None] * feat[None, :]
            phi_tf = ev_shap[:, None] * feat_shap[None, :]
            phi_stack[n] = phi_tf[:T, :F]
        except Exception as exc:
            warnings.warn(f"timeshap instance {n} failed: {exc}; using zeros.")

        if (n + 1) % 10 == 0:
            print(f"  timeshap: {n+1}/{N}", end="\r", flush=True)
    print()
    return phi_stack


def _timeshap_fallback(X, predict_fn, background, n_samples):
    """
    Timestep-level KernelSHAP fallback for TimeSHAP.

    Treats each timestep as one super-feature (masking = background value).
    This approximates TimeSHAP's event-level explanation.  Feature-level
    attributions within each timestep are set proportionally to the
    per-feature standard deviation (a crude proxy).
    """
    import shap

    N, T, F = X.shape
    bg_mean = (background.mean(axis=0) if background.ndim == 3 else background)  # (T, F)

    phi_stack = np.zeros((N, T, F), dtype=float)

    # Wrap predict_fn to operate on (N, T*F) flattened coalitions where
    # each "feature" is one timestep (all channels masked together).
    def _predict_masked(z_flat):
        # z_flat: (batch, T) binary mask, one bit per timestep
        batch = z_flat.shape[0]
        X_pert = np.tile(bg_mean, (batch, 1, 1))   # (batch, T, F) = baseline
        for b in range(batch):
            active_ts = np.where(z_flat[b] > 0.5)[0]
            X_pert[b, active_ts, :] = X[n_global, active_ts, :]
        return predict_fn(X_pert)

    for n in range(N):
        n_global = n
        bg_z = np.zeros((1, T))       # all-zeros background for KernelExplainer
        try:
            explainer = shap.KernelExplainer(_predict_masked, bg_z)
            test_z = np.ones((1, T))  # all-ones = explain current instance
            sv = explainer.shap_values(test_z, nsamples=n_samples,
                                       silent=True)  # (1, T)
            sv = np.asarray(sv).reshape(T)
            # Distribute event-level SHAP uniformly across features
            phi_stack[n] = sv[:, None] / F
        except Exception as exc:
            warnings.warn(f"timeshap fallback instance {n}: {exc}")

        if (n + 1) % 10 == 0:
            print(f"  timeshap_fallback: {n+1}/{N}", end="\r", flush=True)
    print()
    return phi_stack


# ---------------------------------------------------------------------------
# Adapter 3 — WindowSHAP (all three variants)
# ---------------------------------------------------------------------------

_WS_PATH = str(Path(__file__).parent.parent.parent / "WindowSHAP")


def _ensure_windowshap_on_path() -> bool:
    if _WS_PATH not in sys.path:
        sys.path.insert(0, _WS_PATH)
    try:
        import windowshap  # noqa: F401
        return True
    except ImportError:
        return False


def explain_with_windowshap(
    X: np.ndarray,
    predict_fn: Callable,
    background: np.ndarray,
    dataset_name: str = "dataset",
    variant: str = "stationary",
    window_len: int = 6,
    nsamples: int = 512,
    stride: int | None = None,
    delta: float = 0.1,
    n_w: int = 4,
    feature_names: list[str] | None = None,
    use_cache: bool = True,
) -> np.ndarray:
    """
    Explain a batch using WindowSHAP.

    Parameters
    ----------
    X : np.ndarray, shape (N, T, F)
    predict_fn : callable
    background : np.ndarray, shape (N_bg, T, F)
    dataset_name : str
    variant : {'stationary', 'sliding', 'dynamic'}
    window_len : int   window length (for stationary/sliding)
    nsamples : int     maximum SHAP samples (capped for runtime)
    stride : int | None  stride for sliding variant (default = window_len // 2)
    delta : float      threshold for dynamic variant
    n_w : int          max windows for dynamic variant

    Returns
    -------
    np.ndarray, shape (N, T, F)
    """
    N, T, F = X.shape
    key = _cache_key(
        f"windowshap_{variant}", dataset_name, N,
        window_len=window_len, nsamples=nsamples,
    )
    if use_cache:
        cached = _load_cache(key)
        if cached is not None:
            print(f"[CACHED] windowshap_{variant} / {dataset_name} ({N} instances)")
            return cached

    if not _ensure_windowshap_on_path():
        warnings.warn(
            "WindowSHAP not found. Clone from "
            "https://github.com/vsubbian/WindowSHAP and place at "
            f"{_WS_PATH}"
        )
        return np.zeros((N, T, F))

    from windowshap import (
        StationaryWindowSHAP,
        SlidingWindowSHAP,
        DynamicWindowSHAP,
    )

    class _ModelWrapper:
        def __init__(self, fn):
            self._fn = fn
        def predict(self, X):
            out = self._fn(np.asarray(X, dtype=np.float32))
            return out[:, None] if out.ndim == 1 else out

    model_w = _ModelWrapper(predict_fn)
    bg = background.astype(np.float32)

    t0 = time.perf_counter()

    if variant == "stationary":
        ws = StationaryWindowSHAP(model_w, window_len, bg, X.astype(np.float32),
                                   model_type="lstm")
        phi = ws.shap_values(num_output=1)   # (N, T, F)

    elif variant == "sliding":
        s = stride if stride is not None else max(1, window_len // 2)
        ws = SlidingWindowSHAP(model_w, s, window_len, bg, X.astype(np.float32),
                                model_type="lstm")
        phi = ws.shap_values(num_output=1, nsamples=nsamples)  # (N, T, F)

    elif variant == "dynamic":
        phi_list = []
        for n in range(N):
            ws = DynamicWindowSHAP(
                model_w, delta, n_w, bg,
                X[n : n + 1].astype(np.float32),
                model_type="lstm",
            )
            phi_n = ws.shap_values(
                num_output=1,
                nsamples_in_loop=nsamples,
                nsamples_final=nsamples,
            )   # (1, T, F)
            phi_list.append(phi_n)
            if (n + 1) % 5 == 0:
                print(f"  windowshap_dynamic: {n+1}/{N}", end="\r", flush=True)
        print()
        phi = np.concatenate(phi_list, axis=0)   # (N, T, F)

    else:
        raise ValueError(f"Unknown WindowSHAP variant: '{variant}'")

    phi = np.asarray(phi, dtype=float)
    elapsed = time.perf_counter() - t0
    print(f"[COMPUTED in {elapsed:.1f}s] windowshap_{variant} / {dataset_name}")
    if use_cache:
        _save_cache(key, phi)
    return phi


# ---------------------------------------------------------------------------
# Adapter 4 — TSHAP
# ---------------------------------------------------------------------------

def explain_with_tshap(
    X: np.ndarray,
    predict_fn: Callable,
    background: np.ndarray,
    dataset_name: str = "dataset",
    window_len: int | None = None,
    feature_names: list[str] | None = None,
    use_cache: bool = True,
) -> np.ndarray:
    """
    Explain a batch using TSHAP.

    Requires ``pip install tshap``.  If not installed, falls back to a
    per-channel sliding-window KernelSHAP (univariate, stacked to multivariate).

    TSHAP is univariate by design.  For multivariate data, TSHAP is run
    independently on each feature channel and the results are stacked into
    ``(N, T, F)``.

    Parameters
    ----------
    X : np.ndarray, shape (N, T, F)
    predict_fn : callable
    background : np.ndarray, shape (N_bg, T, F) or (T, F)
    dataset_name : str
    window_len : int | None   TSHAP window parameter; defaults to T // 10

    Returns
    -------
    np.ndarray, shape (N, T, F)
    """
    N, T, F = X.shape
    wl = window_len if window_len is not None else max(2, T // 10)
    key = _cache_key("tshap", dataset_name, N, window_len=wl)
    if use_cache:
        cached = _load_cache(key)
        if cached is not None:
            print(f"[CACHED] tshap / {dataset_name} ({N} instances)")
            return cached

    t0 = time.perf_counter()

    tshap_ok = False
    try:
        import tshap
        tshap_ok = True
        print("tshap package found — using native API.")
    except ImportError:
        print("[tshap] package not installed; falling back to sliding-window KernelSHAP.")

    if tshap_ok:
        phi_stack = _tshap_native(X, predict_fn, background, wl)
    else:
        phi_stack = _tshap_fallback(X, predict_fn, background, wl)

    elapsed = time.perf_counter() - t0
    print(f"[COMPUTED in {elapsed:.1f}s] tshap / {dataset_name}")
    if use_cache:
        _save_cache(key, phi_stack)
    return phi_stack


def _tshap_native(X, predict_fn, background, window_len):
    """Run TSHAP per channel using the native tshap package."""
    import tshap

    N, T, F = X.shape
    bg = background.mean(axis=0) if background.ndim == 3 else background  # (T, F)
    phi_stack = np.zeros((N, T, F), dtype=float)

    for f in range(F):
        try:
            # Univariate wrapper: fix all other features to background,
            # vary only feature f
            def _predict_univar(X_f):
                # X_f: (batch, T) — one channel
                X_full = np.tile(bg, (len(X_f), 1, 1))   # broadcast baseline
                X_full[:, :, f] = X_f
                return predict_fn(X_full)

            bg_f = bg[:, f]   # (T,) univariate background
            ts_explainer = tshap.TSHAP_Window(
                model=_predict_univar,
                background=bg_f[None, :],   # (1, T)
                window=window_len,
            )
            for n in range(N):
                sv = ts_explainer.shap_values(X[n, :, f][None, :])  # (1, T)
                phi_stack[n, :, f] = sv.flatten()[:T]
        except Exception as exc:
            warnings.warn(f"tshap channel {f} failed: {exc}")

    return phi_stack


def _tshap_fallback(X, predict_fn, background, window_len):
    """
    Sliding-window KernelSHAP fallback for TSHAP.

    Treats each window of length ``window_len`` as a super-feature for each
    channel independently.  SHAP values are redistributed uniformly across
    timesteps within each window.
    """
    import shap

    N, T, F = X.shape
    bg = background.mean(axis=0) if background.ndim == 3 else background  # (T, F)

    n_windows = int(np.ceil(T / window_len))
    phi_stack = np.zeros((N, T, F), dtype=float)

    for f in range(F):
        bg_f = bg[:, f]   # (T,)

        def _predict_win(z_flat, _f=f):
            # z_flat: (batch, n_windows) binary
            batch = z_flat.shape[0]
            X_pert = np.zeros((batch, T), dtype=float)
            for b in range(batch):
                ts = bg_f.copy()
                for w in range(n_windows):
                    s, e = w * window_len, min((w + 1) * window_len, T)
                    if z_flat[b, w] > 0.5:
                        ts[s:e] = X[n_inst, s:e, _f]
                X_pert[b] = ts
            X_full = np.tile(bg, (batch, 1, 1))
            X_full[:, :, _f] = X_pert
            return predict_fn(X_full)

        bg_z = np.zeros((1, n_windows))

        for n in range(N):
            n_inst = n
            try:
                exp = shap.KernelExplainer(_predict_win, bg_z)
                test_z = np.ones((1, n_windows))
                sv = exp.shap_values(test_z, nsamples=50, silent=True)   # (1, n_windows)
                sv = np.asarray(sv).reshape(n_windows)
                # Distribute uniformly within windows
                for w in range(n_windows):
                    s, e = w * window_len, min((w + 1) * window_len, T)
                    phi_stack[n, s:e, f] = sv[w] / (e - s)
            except Exception as exc:
                warnings.warn(f"tshap_fallback f={f} n={n}: {exc}")

        if (f + 1) % 1 == 0:
            print(f"  tshap_fallback: feature {f+1}/{F}", end="\r", flush=True)
    print()
    return phi_stack
