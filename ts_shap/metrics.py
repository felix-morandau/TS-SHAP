"""
metrics.py
==========
Model-agnostic evaluation metrics for comparing SHAP explainers on
multivariate time series.

All batch functions expect ``phi_tf_batch`` of shape ``(N, T, F)`` —
timestep-resolution SHAP values as produced by :func:`expand_to_timesteps`
or directly by WindowSHAP's ``shap_values()`` call.

Functions
---------
bce_loss            – binary cross-entropy, vectorised, returns a scalar
perturbation_ratio  – BCE/MSE change after flipping top-importance atoms
sequence_ratio      – BCE/MSE change after replacing top-importance timesteps
deletion_auc        – area under the progressive-deletion degradation curve
runtime_seconds     – wall-clock time to produce N explanations
faithfulness_cosine – cosine similarity to ground-truth importance mask
aggregate_scores    – drop NaN rows, return (mean, stderr, n)
"""

from __future__ import annotations

import time

import numpy as np


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _task_loss(y_true: np.ndarray, y_pred: np.ndarray, task: str) -> float:
    """Compute task-appropriate loss scalar."""
    if task == "regression":
        return float(np.mean((np.asarray(y_true) - np.asarray(y_pred).flatten()) ** 2))
    # classification
    y_pred = np.asarray(y_pred)
    if y_pred.ndim == 2:
        # multiclass: NLL of the true class
        n = len(y_true)
        probs = np.clip(y_pred, 1e-7, 1.0 - 1e-7)
        idx = np.asarray(y_true, dtype=int)
        return float(-np.mean(np.log(probs[np.arange(n), idx])))
    # binary
    return bce_loss(y_true, y_pred)


# ---------------------------------------------------------------------------
# Public loss functions
# ---------------------------------------------------------------------------

def bce_loss(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eps: float = 1e-7,
) -> float:
    """
    Vectorised binary cross-entropy, averaged over all samples.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth binary labels (0 or 1).
    y_pred : np.ndarray
        Predicted probabilities; clipped to ``[eps, 1-eps]`` internally.
    eps : float, default 1e-7
        Numerical stability clip value.

    Returns
    -------
    float
    """
    p = np.clip(y_pred, eps, 1.0 - eps)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


# ---------------------------------------------------------------------------
# Faithfulness metrics
# ---------------------------------------------------------------------------

def perturbation_ratio(
    X: np.ndarray,
    y: np.ndarray,
    phi_tf_batch: np.ndarray,
    predict_fn,
    top_p: float = 0.9,
    task: str = "classification",
) -> float:
    """
    Perturbation faithfulness metric (Nayebi et al. 2023).

    For each instance, identifies the atoms (timestep, feature) whose
    absolute SHAP magnitude exceeds the ``top_p``-th percentile (i.e. the
    top ``(1 - top_p)`` fraction) and flips them to the maximum-contrast
    value ``x_max - x``.  Returns the ratio of the task loss on the
    perturbed dataset to the loss on the originals, expressed as a percentage.

    Higher ratio → larger prediction change → better explanation quality.

    Parameters
    ----------
    X : np.ndarray, shape (N, T, F)
        Original test instances.
    y : np.ndarray, shape (N,)
        Ground-truth labels (class indices for classification, values for regression).
    phi_tf_batch : np.ndarray, shape (N, T, F)
        Timestep-resolution SHAP values.
    predict_fn : callable
        ``predict_fn(X) -> np.ndarray`` of shape ``(N,)`` or ``(N, K)``.
    top_p : float, default 0.9
        Percentile threshold; atoms above this percentile are perturbed.
    task : {'classification', 'regression'}, default 'classification'
        Which loss function to use.

    Returns
    -------
    float
        ``loss_perturbed / loss_original * 100``, or ``np.nan`` if the
        original loss is near zero.
    """
    F = phi_tf_batch.shape[2]
    preds_orig = predict_fn(X)
    loss_orig = _task_loss(y, preds_orig, task)
    if loss_orig < 1e-4:
        return np.nan

    X_pert = X.copy()
    for n in range(len(X)):
        importance = np.abs(phi_tf_batch[n])
        flat_imp = importance.flatten()
        threshold = np.percentile(flat_imp, top_p * 100)
        top_atoms = np.where(flat_imp > threshold)[0]
        if len(top_atoms) == 0:
            top_atoms = [np.argmax(flat_imp)]
        for atom in top_atoms:
            t, f = divmod(int(atom), F)
            X_pert[n, t, f] = X[n, :, f].max() - X[n, t, f]

    preds_pert = predict_fn(X_pert)
    return _task_loss(y, preds_pert, task) / loss_orig * 100.0


def sequence_ratio(
    X: np.ndarray,
    y: np.ndarray,
    phi_tf_batch: np.ndarray,
    predict_fn,
    top_p: float = 0.9,
    task: str = "classification",
) -> float:
    """
    Sequence faithfulness metric (Nayebi et al. 2023).

    For each instance, identifies the timesteps whose summed absolute SHAP
    magnitude across features exceeds the ``top_p``-th percentile (i.e. the
    top ``(1 - top_p)`` fraction of timesteps) and replaces those timesteps
    with the instance's temporal mean.  Returns the ratio of the task loss
    on the modified dataset to the loss on the originals.

    Parameters
    ----------
    X : np.ndarray, shape (N, T, F)
    y : np.ndarray
    phi_tf_batch : np.ndarray, shape (N, T, F)
    predict_fn : callable
    top_p : float, default 0.9
    task : {'classification', 'regression'}, default 'classification'

    Returns
    -------
    float
        ``loss_replaced / loss_original * 100``, or ``np.nan``.
    """
    preds_orig = predict_fn(X)
    loss_orig = _task_loss(y, preds_orig, task)
    if loss_orig < 1e-4:
        return np.nan

    X_seq = X.copy()
    for n in range(len(X)):
        ts_imp = np.abs(phi_tf_batch[n]).sum(axis=1)
        threshold = np.percentile(ts_imp, top_p * 100)
        top_ts = np.where(ts_imp > threshold)[0]
        if len(top_ts) == 0:
            top_ts = [np.argmax(ts_imp)]
        temporal_mean = X[n].mean(axis=0)
        for t in top_ts:
            X_seq[n, t, :] = temporal_mean

    preds_seq = predict_fn(X_seq)
    return _task_loss(y, preds_seq, task) / loss_orig * 100.0


def deletion_auc(
    X: np.ndarray,
    y: np.ndarray,
    phi_tf_batch: np.ndarray,
    predict_fn,
    task: str = "classification",
    n_steps: int = 10,
    background: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Area under the progressive-deletion degradation curve.

    Progressively deletes the top-k% most important atoms (k sweeping
    from 5 % to 50 % in ``n_steps`` steps). At each step the task loss
    is recorded.  The area under this curve (trapezoidal rule) is returned.

    Higher AUC means that deleting high-importance atoms causes more
    performance degradation, i.e. the explanation correctly identifies
    important features.

    Parameters
    ----------
    X : np.ndarray, shape (N, T, F)
    y : np.ndarray
    phi_tf_batch : np.ndarray, shape (N, T, F)
    predict_fn : callable
    task : {'classification', 'regression'}, default 'classification'
    n_steps : int, default 10
    background : np.ndarray, shape (T, F) | None
        Value to substitute for deleted atoms.  ``None`` uses each
        instance's own temporal mean.

    Returns
    -------
    auc : float
    deletion_fracs : np.ndarray, shape (n_steps,)
    losses : np.ndarray, shape (n_steps,)
    """
    N, T, F = X.shape
    deletion_fracs = np.linspace(0.05, 0.50, n_steps)
    losses = []

    for frac in deletion_fracs:
        X_del = X.copy()
        for n in range(N):
            flat_imp = np.abs(phi_tf_batch[n]).flatten()
            n_del = max(1, int(frac * len(flat_imp)))
            top_atoms = np.argsort(flat_imp)[-n_del:]
            for atom in top_atoms:
                t, f = divmod(int(atom), F)
                if background is not None:
                    X_del[n, t, f] = background[t, f]
                else:
                    X_del[n, t, f] = X[n, :, f].mean()
        preds = predict_fn(X_del)
        losses.append(_task_loss(y, preds, task))

    losses_arr = np.array(losses)
    auc = float(np.trapezoid(losses_arr, deletion_fracs))
    return auc, deletion_fracs, losses_arr


def runtime_seconds(
    explainer_fn,
    X_sample: np.ndarray,
    n_instances: int,
) -> tuple[float, float]:
    """
    Measure wall-clock time to produce explanations for ``n_instances`` samples.

    Parameters
    ----------
    explainer_fn : callable
        ``explainer_fn(X) -> (N, T, F)`` explanation array.
    X_sample : np.ndarray, shape (N_pool, T, F)
        Pool of instances to draw from.
    n_instances : int
        How many to explain.

    Returns
    -------
    elapsed : float
        Total elapsed seconds.
    per_instance : float
        Elapsed seconds per instance.
    """
    X = X_sample[:n_instances]
    t0 = time.perf_counter()
    explainer_fn(X)
    elapsed = time.perf_counter() - t0
    return elapsed, elapsed / max(n_instances, 1)


def faithfulness_cosine(
    phi_tf_batch: np.ndarray,
    ground_truth_importance: np.ndarray | None,
) -> float:
    """
    Cosine similarity between SHAP values and a ground-truth importance mask.

    Only meaningful on synthetic datasets where the generating process
    specifies which timesteps/features drove the label.  Returns ``np.nan``
    when ``ground_truth_importance`` is ``None``.

    Parameters
    ----------
    phi_tf_batch : np.ndarray, shape (N, T, F)
    ground_truth_importance : np.ndarray, shape (N, T, F) | None
        Binary or continuous importance mask (0 = not important, 1 = important).

    Returns
    -------
    float
        Mean cosine similarity across instances, or ``np.nan``.
    """
    if ground_truth_importance is None:
        return np.nan

    cosines = []
    for n in range(len(phi_tf_batch)):
        a = phi_tf_batch[n].flatten().astype(float)
        b = np.asarray(ground_truth_importance[n]).flatten().astype(float)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a < 1e-10 or norm_b < 1e-10:
            continue
        cosines.append(float(np.dot(a, b) / (norm_a * norm_b)))

    return float(np.mean(cosines)) if cosines else np.nan


# ---------------------------------------------------------------------------
# Aggregation utility
# ---------------------------------------------------------------------------

def aggregate_scores(
    scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Drop NaN rows from a score matrix and return summary statistics.

    Parameters
    ----------
    scores : np.ndarray
        Array of per-instance scores.  May be 1-D ``(N,)`` or 2-D
        ``(N, K)`` (e.g. one column per metric or percentile threshold).
        Rows containing any NaN are removed before aggregation.

    Returns
    -------
    mean : np.ndarray
        Column-wise mean of the valid rows.
    stderr : np.ndarray
        Column-wise standard error (``std / sqrt(n)``).
    n : int
        Number of valid (non-NaN) rows used.
    """
    arr = np.asarray(scores, dtype=float)
    if arr.ndim == 1:
        mask = ~np.isnan(arr)
    else:
        mask = ~np.isnan(arr).any(axis=1)
    valid = arr[mask]
    n = len(valid)
    denom = max(n, 1)
    mean = valid.mean(axis=0)
    stderr = valid.std(axis=0, ddof=min(1, n - 1)) / np.sqrt(denom)
    return mean, stderr, n
