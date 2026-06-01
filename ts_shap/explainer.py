"""
ts_shap_explainer.py
====================
Custom model-agnostic Kernel-SHAP framework for multivariate time series data.

Design pillars
--------------
* **Model-agnostic**: the model is accessed exclusively through a ``predict_fn``
  callable that maps (n_samples, T, F) arrays -> (n_samples,) scalars.
* **Decoupled segmentation**: segment boundaries arrive as pre-computed indices
  produced by an external segmentation module (see ``segmentation.py``).
* **Mode-specific baselines**:
  - *window mode*: each masked window is replaced by a **fixed, coalition-independent**
    reference -- the dataset mean (``background_dataset.mean(axis=0)``) when one is
    provided, otherwise the instance's own temporal mean broadcast across time.
    Coalition-independence is required so that the value function v(z) is linear in z,
    as assumed by Kernel SHAP.
  - *feature mode*: masked (window, feature) atoms are replaced with the
    dataset-mean time series for that feature, precomputed from a background
    dataset supplied at construction time.
* **Two explanation modes**:
  - *window*  - entire windows treated as super-features.
  - *feature* - individual (window, feature) pairs treated as atomic features.
* **Global aggregation**: local Shapley values from multiple instances per window
  are pooled into a single global explanation array.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable, Literal, Sequence

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Public data containers
# ---------------------------------------------------------------------------

@dataclass
class WindowExplanation:
    """
    Stores the Shapley values for a single *window-level* explanation.

    Attributes
    ----------
    shap_values : np.ndarray, shape (n_windows,)
        Shapley value attributed to each window (super-feature).
    base_value : float
        The model output when all windows are replaced by their baselines
        (global instance mean), i.e. the 'empty-coalition' prediction.
    instance : np.ndarray, shape (T, F)
        The original time series instance that was explained.
    segment_boundaries : list[tuple[int, int]]
        ``[(start0, end0), (start1, end1), ...]`` defining each window.
    """
    shap_values: np.ndarray
    base_value: float
    instance: np.ndarray
    segment_boundaries: list[tuple[int, int]]


@dataclass
class FeatureExplanation:
    """
    Stores the Shapley values for a single *feature-level* explanation.

    Attributes
    ----------
    shap_values : np.ndarray, shape (n_windows, n_features)
        Shapley value for each (window, feature) combination.
    base_value : float
        The model output when every (window, feature) atom is replaced by the
        dataset-mean value at the corresponding (timestep, feature) position.
    instance : np.ndarray, shape (T, F)
        The original time series instance that was explained.
    segment_boundaries : list[tuple[int, int]]
        ``[(start0, end0), ...]`` defining each window.
    feature_names : list[str]
        Names of the F features.
    """
    shap_values: np.ndarray
    base_value: float
    instance: np.ndarray
    segment_boundaries: list[tuple[int, int]]
    feature_names: list[str]


@dataclass
class GlobalExplanation:
    """
    Aggregated explanation across multiple instances and windows.

    Attributes
    ----------
    global_shap : np.ndarray
        - *window mode*:  shape (n_windows,)
        - *feature mode*: shape (n_windows, n_features)
        Mean absolute Shapley values averaged over sampled instances.
    std_shap : np.ndarray
        Standard deviation of the Shapley values (same shape as
        ``global_shap``).
    local_explanations : list[WindowExplanation | FeatureExplanation]
        All local explanations that contributed to the global average.
    mode : str
        ``'window'`` or ``'feature'``.
    feature_names : list[str]
        Names of the F features (empty list for window mode).
    """
    global_shap: np.ndarray
    std_shap: np.ndarray
    local_explanations: list[WindowExplanation | FeatureExplanation]
    mode: str
    feature_names: list[str] = field(default_factory=list)


@dataclass
class AdaptiveGlobalExplanation:
    """
    Result of :py:meth:`TimeSeriesSHAPExplainer.explain_global_adaptive`.

    Attributes
    ----------
    phi_timestep : np.ndarray, shape (N, T, F)
        Per-instance timestep-projected SHAP values.  Each slice
        ``phi_timestep[k]`` is the output of :func:`expand_to_timesteps`
        for instance ``k``.
    global_mean : np.ndarray, shape (T, F)
        Element-wise mean of ``|phi_timestep|`` across instances (axis 0).
        Suitable for passing to :func:`plot_timestep_heatmap`.
    feature_mean : np.ndarray, shape (F,)
        Mean of ``|phi_timestep|`` across both instances and timesteps
        (axes 0 and 1).  Suitable for ranked-bar global importance charts.
    instance_indices : np.ndarray, shape (N,)
        Indices into the original dataset identifying which instances were
        explained.
    feature_names : list[str]
        Names of the F features.
    """
    phi_timestep: np.ndarray
    global_mean: np.ndarray
    feature_mean: np.ndarray
    instance_indices: np.ndarray
    feature_names: list[str]


# ---------------------------------------------------------------------------
# Timestep-projection utility
# ---------------------------------------------------------------------------

def expand_to_timesteps(
    explanation: "FeatureExplanation | np.ndarray",
    boundaries: list[tuple[int, int]] | None = None,
    T: int | None = None,
) -> np.ndarray:
    """
    Project window-space (M, F) SHAP values to timestep-space (T, F).

    Implements uniform redistribution (Nayebi et al. 2023, Eq. 5): each
    window's SHAP value is divided by the window length and broadcast across
    every timestep in that window.

    Parameters
    ----------
    explanation : FeatureExplanation or np.ndarray of shape (M, F)
        When a ``FeatureExplanation`` is passed, ``boundaries`` and ``T`` are
        inferred from the object and must **not** be supplied.
        When a raw ``(M, F)`` array is passed, both ``boundaries`` and ``T``
        are required.
    boundaries : list of (int, int) | None
        Required when ``explanation`` is a raw array; ignored otherwise.
    T : int | None
        Total number of timesteps.  Required when ``explanation`` is a raw
        array; ignored otherwise.

    Returns
    -------
    np.ndarray, shape (T, F)
    """
    if isinstance(explanation, FeatureExplanation):
        if boundaries is not None or T is not None:
            raise ValueError(
                "Do not pass `boundaries` or `T` when `explanation` is a "
                "FeatureExplanation — they are inferred from the object."
            )
        phi_wf = explanation.shap_values
        boundaries = explanation.segment_boundaries
        T = explanation.instance.shape[0]
    else:
        phi_wf = np.asarray(explanation, dtype=float)
        if phi_wf.ndim != 2:
            raise ValueError(
                f"`explanation` array must be 2-D (M, F), got shape {phi_wf.shape}."
            )
        if boundaries is None or T is None:
            raise ValueError(
                "When `explanation` is a raw array, both `boundaries` and `T` "
                "are required."
            )

    F = phi_wf.shape[1]
    out = np.zeros((T, F), dtype=float)
    for w, (s, e) in enumerate(boundaries):
        out[s:e] = phi_wf[w] / (e - s)
    return out


# ---------------------------------------------------------------------------
# Core SHAP solver (weighted least squares / Kernel SHAP style)
# ---------------------------------------------------------------------------

def _kernel_shap_weights(n_features: int, coalition_sizes: np.ndarray) -> np.ndarray:
    """
    Compute Kernel SHAP sampling weights for a batch of coalitions.

    The weight for a coalition of size ``|z|`` out of ``M`` features is:

        w(z) = (M - 1) / (C(M, |z|) * |z| * (M - |z|))

    Edge cases (|z|=0 or |z|=M) are assigned a large weight so the
    boundary conditions (all-off / all-on predictions) anchor the
    regression.

    Log-space computation with max-normalisation prevents underflow when M
    is large (e.g. M = n_windows x n_features = 68 for feature mode).
    Normalising by subtracting the maximum log-weight before exponentiating
    rescales all regular weights so the largest equals 1.0; it does not
    affect the WLS solution because multiplying all weights by the same
    constant leaves the regression optimum unchanged.

    Parameters
    ----------
    n_features : int
        Total number of features (M).
    coalition_sizes : np.ndarray, shape (N,)
        Number of 'active' features in each sampled coalition.

    Returns
    -------
    weights : np.ndarray, shape (N,)
    """
    M = n_features
    large = 1e6  # anchor weight for boundary conditions

    # First pass: collect log-weights for non-boundary coalitions
    log_weights = np.empty(len(coalition_sizes))
    is_boundary = np.empty(len(coalition_sizes), dtype=bool)

    for i, sz in enumerate(coalition_sizes):
        if sz == 0 or sz == M:
            is_boundary[i] = True
            log_weights[i] = 0.0  # placeholder
        else:
            is_boundary[i] = False
            binom = _log_binom(M, int(sz))
            log_weights[i] = (
                np.log(M - 1)
                - binom
                - np.log(int(sz))
                - np.log(M - int(sz))
            )

    # Normalise regular weights to avoid underflow: shift so max log-weight = 0
    # (equivalent to dividing all regular weights by their maximum value).
    regular_mask = ~is_boundary
    if regular_mask.any():
        max_lw = log_weights[regular_mask].max()
        weights = np.where(is_boundary, large, np.exp(log_weights - max_lw))
    else:
        weights = np.where(is_boundary, large, 0.0)

    return weights


def _log_binom(n: int, k: int) -> float:
    """Natural log of C(n, k) via log-gamma for numerical stability."""
    from math import lgamma
    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)


def _weighted_least_squares_shap(
    Z: np.ndarray,
    fx: np.ndarray,
    weights: np.ndarray,
    base_value: float,
) -> np.ndarray:
    """
    Solve for Shapley values via weighted least-squares regression.

    Minimises  sum_i  w_i * (phi*z_i - (f(x_i) - v(empty)))^2

    The efficiency axiom (sum_j phi_j = f(x) - v(empty)) is enforced implicitly by
    assigning a large weight (1e6) to the all-ones coalition row, which
    strongly anchors the regression to the correct sum.  A ridge regulariser
    (lam = 1e-6) provides numerical stability without meaningfully distorting
    the solution given that anchor weight.

    Parameters
    ----------
    Z : np.ndarray, shape (N, M)
        Binary coalition matrix (1 = feature present, 0 = replaced).
    fx : np.ndarray, shape (N,)
        Model predictions for each coalition.
    weights : np.ndarray, shape (N,)
        Kernel SHAP weights.
    base_value : float
        Model prediction with all features replaced (v(empty)).

    Returns
    -------
    phi : np.ndarray, shape (M,)
        Shapley value estimates.
    """
    y = fx - base_value                  # centred targets

    # Scale each row of Z by its weight -- avoids constructing an (NxN) diagonal
    # matrix and reduces cost from O(M*N^2) to O(M*N*M).
    Zw = Z * weights[:, None]            # (N, M)

    # WLS normal equations:  (Z^T W Z + lamI) phi = Z^T W y
    A = Zw.T @ Z + 1e-6 * np.eye(Z.shape[1])
    b = Zw.T @ y

    try:
        phi = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        phi = np.linalg.lstsq(A, b, rcond=None)[0]

    return phi


# ---------------------------------------------------------------------------
# Main explainer class
# ---------------------------------------------------------------------------

class TimeSeriesSHAPExplainer:
    """
    Model-agnostic Kernel-SHAP explainer for multivariate time series.

    Parameters
    ----------
    predict_fn : Callable[[np.ndarray], np.ndarray]
        Black-box prediction function.  Signature::

            predict_fn(X: np.ndarray) -> np.ndarray

        where ``X`` has shape ``(batch, T, F)`` and the return value has
        shape ``(batch,)``.
    n_perturbations : int, default 512
        Number of random coalition samples drawn per local explanation.
        Higher values give more accurate Shapley estimates at the cost of
        more ``predict_fn`` calls.
    instances_per_window : int, default 32
        When computing a *global* explanation, this many instances are
        sampled uniformly from each window and explained locally.  Their
        Shapley values are then averaged to form the global attribution.
    random_state : int | None, default None
        Seed for the internal NumPy RNG for reproducibility.
    feature_names : list[str] | None, default None
        Human-readable names for the F features.  If ``None``, names are
        auto-generated as ``['f0', 'f1', ...]``.
    background_dataset : np.ndarray | None, default None
        Dataset of shape ``(N, T, F)`` used to compute the per-feature mean
        time series for *feature-mode* baselines.  Required when calling
        :py:meth:`explain_instance` with ``mode='feature'``.  When omitted,
        :py:meth:`explain_global` automatically derives the mean from the
        dataset it receives.

    Examples
    --------
    >>> explainer = TimeSeriesSHAPExplainer(predict_fn=my_model.predict,
    ...                                     n_perturbations=256,
    ...                                     random_state=42,
    ...                                     background_dataset=train_data)
    >>> local_exp = explainer.explain_instance(ts_array, segment_boundaries,
    ...                                        mode='window')
    >>> global_exp = explainer.explain_global(ts_dataset, segment_boundaries)
    """

    def __init__(
        self,
        predict_fn: Callable[[np.ndarray], np.ndarray],
        n_perturbations: int = 512,
        instances_per_window: int = 32,
        random_state: int | None = None,
        feature_names: list[str] | None = None,
        background_dataset: np.ndarray | None = None,
    ) -> None:
        if not callable(predict_fn):
            raise TypeError("`predict_fn` must be callable.")
        if n_perturbations < 2:
            raise ValueError("`n_perturbations` must be >= 2.")
        if instances_per_window < 1:
            raise ValueError("`instances_per_window` must be >= 1.")

        self.predict_fn = predict_fn
        self.n_perturbations = n_perturbations
        self.instances_per_window = instances_per_window
        self.rng = np.random.default_rng(random_state)
        self._feature_names: list[str] | None = feature_names

        if background_dataset is not None:
            bg = self._coerce_dataset(background_dataset)
            self._dataset_mean: np.ndarray | None = bg.mean(axis=0)  # (T, F)
        else:
            self._dataset_mean = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def explain_instance(
        self,
        instance: np.ndarray,
        segment_boundaries: Sequence[tuple[int, int]],
        mode: Literal["window", "feature"] = "window",
    ) -> WindowExplanation | FeatureExplanation:
        """
        Compute a local Shapley explanation for a single time series.

        Parameters
        ----------
        instance : np.ndarray, shape (T, F)
            A single multivariate time series sample.
        segment_boundaries : sequence of (int, int)
            Pre-computed window boundaries as ``[(start, end), ...]`` where
            *end* is **exclusive** (Python slice convention).  Produced by
            the external segmentation module.
        mode : {'window', 'feature'}, default 'window'
            - ``'window'``:  treat each window as one super-feature.
            - ``'feature'``: treat each (window, feature) pair as one
              atomic feature.  Requires ``background_dataset`` to have been
              supplied at construction time.

        Returns
        -------
        WindowExplanation or FeatureExplanation
            The local Shapley attribution.
        """
        instance = np.asarray(instance, dtype=float)
        self._validate_instance(instance)
        boundaries = list(segment_boundaries)
        self._validate_boundaries(boundaries, instance.shape[0])

        feature_names = self._resolve_feature_names(instance.shape[1])

        if mode == "window":
            return self._explain_window_mode(instance, boundaries)
        elif mode == "feature":
            if self._dataset_mean is None:
                raise RuntimeError(
                    "Feature mode requires a background dataset for baselines. "
                    "Pass `background_dataset` when constructing the explainer."
                )
            return self._explain_feature_mode(
                instance, boundaries, feature_names, self._dataset_mean
            )
        else:
            raise ValueError(f"Unknown mode '{mode}'. Choose 'window' or 'feature'.")

    def explain_global(
        self,
        dataset: np.ndarray | pd.DataFrame,
        segment_boundaries: Sequence[tuple[int, int]],
        mode: Literal["window", "feature"] = "window",
    ) -> GlobalExplanation:
        """
        Compute a global Shapley explanation by aggregating local ones.

        For each window, ``instances_per_window`` time series are sampled
        uniformly from ``dataset`` (with replacement if necessary) and
        explained locally.  The global attribution is the mean of the
        **absolute** Shapley values across all sampled instances.

        Both modes use a fixed, coalition-independent reference for masked atoms.
        For *window mode*, the reference is the stored ``background_dataset`` mean
        (or the per-instance temporal mean when none was supplied).
        For *feature mode*, the dataset-mean baseline is taken from
        ``background_dataset`` if it was supplied at construction, otherwise
        it is computed from ``dataset`` itself.

        Parameters
        ----------
        dataset : np.ndarray, shape (N, T, F)  or  pd.DataFrame
            Collection of time series instances.  If a ``DataFrame`` is
            provided it must have shape ``(N * T, F)`` with a two-level
            index ``(instance_id, timestep)`` and will be converted
            automatically.
        segment_boundaries : sequence of (int, int)
            Window definitions (same for every instance in the dataset).
        mode : {'window', 'feature'}, default 'window'
            Explanation granularity (see :py:meth:`explain_instance`).

        Returns
        -------
        GlobalExplanation
        """
        X = self._coerce_dataset(dataset)
        N, T, F = X.shape
        boundaries = list(segment_boundaries)
        self._validate_boundaries(boundaries, T)
        feature_names = self._resolve_feature_names(F)

        # For feature mode: prefer stored background mean; fall back to dataset mean.
        dataset_mean = (
            self._dataset_mean if self._dataset_mean is not None else X.mean(axis=0)
        )

        n_windows = len(boundaries)
        total_samples = n_windows * self.instances_per_window

        # Sample instance indices (with replacement when dataset is small)
        replace = total_samples > N
        idx = self.rng.choice(N, size=total_samples, replace=replace)

        local_explanations: list[WindowExplanation | FeatureExplanation] = []
        for i in idx:
            if mode == "window":
                exp = self._explain_window_mode(X[i], boundaries)
            elif mode == "feature":
                exp = self._explain_feature_mode(
                    X[i], boundaries, feature_names, dataset_mean
                )
            else:
                raise ValueError(f"Unknown mode '{mode}'. Choose 'window' or 'feature'.")
            local_explanations.append(exp)

        # Stack and aggregate
        shap_stack = np.stack([e.shap_values for e in local_explanations], axis=0)
        global_shap = np.mean(np.abs(shap_stack), axis=0)
        std_shap    = np.std(np.abs(shap_stack),  axis=0)

        return GlobalExplanation(
            global_shap=global_shap,
            std_shap=std_shap,
            local_explanations=local_explanations,
            mode=mode,
            feature_names=feature_names if mode == "feature" else [],
        )

    def explain_global_adaptive(
        self,
        dataset: np.ndarray,
        segmentation_fn: Callable[[np.ndarray], list[tuple[int, int]]],
        n_instances: int | None = None,
        mode: Literal["feature"] = "feature",
        verbose: bool = False,
    ) -> "AdaptiveGlobalExplanation":
        """
        Global explanation with per-instance adaptive segmentation.

        Unlike :py:meth:`explain_global`, which requires a single fixed set of
        window boundaries shared by all instances, this method calls
        ``segmentation_fn`` on each instance individually.  Results are
        aggregated in timestep space so that variable-length boundaries remain
        comparable across the dataset.

        Parameters
        ----------
        dataset : np.ndarray, shape (N, T, F)
            Collection of time series instances.
        segmentation_fn : callable
            A function with signature
            ``(np.ndarray of shape (T, F)) -> list[tuple[int, int]]``
            that returns per-instance window boundaries.
            ``PELTSegmentation(...).segment`` is the primary intended value.
        n_instances : int | None, default None
            Number of instances to sample and explain.  ``None`` uses all N.
            Sampling is with replacement when ``n_instances > N``.
        mode : {'feature'}, default 'feature'
            Only ``'feature'`` mode is supported; window mode is not supported
            because window-space SHAP shapes vary per instance when boundaries
            are adaptive.
        verbose : bool, default False
            If ``True``, print progress every 10 instances.

        Returns
        -------
        AdaptiveGlobalExplanation
        """
        if mode != "feature":
            raise NotImplementedError(
                "explain_global_adaptive only supports mode='feature'. "
                "For window mode with fixed boundaries use explain_global()."
            )
        if self._dataset_mean is None:
            raise RuntimeError(
                "explain_global_adaptive requires a background_dataset for "
                "baselines. Pass `background_dataset` when constructing the explainer."
            )

        X = self._coerce_dataset(dataset)
        N, T, F = X.shape
        feature_names = self._resolve_feature_names(F)

        if n_instances is None:
            idx = np.arange(N)
        else:
            replace = n_instances > N
            idx = self.rng.choice(N, size=n_instances, replace=replace)

        n = len(idx)
        phi_stack = np.zeros((n, T, F), dtype=float)

        for k, i in enumerate(idx):
            bounds = segmentation_fn(X[i])
            exp = self._explain_feature_mode(
                X[i], bounds, feature_names, self._dataset_mean
            )
            phi_stack[k] = expand_to_timesteps(exp)
            if verbose and (k + 1) % 10 == 0:
                print(f"  global_adaptive: {k + 1}/{n}")

        abs_stack = np.abs(phi_stack)
        return AdaptiveGlobalExplanation(
            phi_timestep=phi_stack,
            global_mean=abs_stack.mean(axis=0),
            feature_mean=abs_stack.mean(axis=(0, 1)),
            instance_indices=idx,
            feature_names=feature_names,
        )

    # ------------------------------------------------------------------
    # Window-mode internals
    # ------------------------------------------------------------------

    def _explain_window_mode(
        self,
        instance: np.ndarray,
        boundaries: list[tuple[int, int]],
    ) -> WindowExplanation:
        """
        Run Kernel-SHAP with *windows* as super-features.

        Each coalition z in {0,1}^M (M = number of windows) defines which
        windows are 'active'.  Inactive windows are filled from a fixed
        coalition-independent reference (see :py:meth:`_apply_window_coalition`).
        """
        M = len(boundaries)
        T, F = instance.shape

        # Fixed reference for masked windows -- must be coalition-independent so that
        # the value function v(z) is well-approximated by the linear Kernel SHAP model.
        # Dataset mean is preferred because it represents the marginal distribution;
        # without a background we fall back to the instance's temporal mean (still
        # coalition-independent, still valid, but lower contrast for typical instances).
        if self._dataset_mean is not None:
            window_baseline: np.ndarray = self._dataset_mean          # (T, F)
        else:
            window_baseline = np.broadcast_to(
                instance.mean(axis=0, keepdims=True), (T, F)
            ).copy()

        # Base value: all windows masked -> entire series replaced by window_baseline.
        base_input = self._apply_window_coalition(
            instance, boundaries, np.zeros(M, dtype=bool), window_baseline
        )
        base_value = float(self.predict_fn(base_input[None])[0])

        # Sample coalitions (includes all-zeros and all-ones as anchors).
        Z, coalitions = self._sample_coalitions(M, self.n_perturbations)

        perturbed = np.stack(
            [
                self._apply_window_coalition(instance, boundaries, c, window_baseline)
                for c in coalitions
            ],
            axis=0,
        )  # (n_perturbations+2, T, F)
        fx = self.predict_fn(perturbed)  # (n_perturbations+2,)

        sizes = coalitions.sum(axis=1)
        weights = _kernel_shap_weights(M, sizes)
        phi = _weighted_least_squares_shap(Z, fx, weights, base_value)

        return WindowExplanation(
            shap_values=phi,
            base_value=base_value,
            instance=instance,
            segment_boundaries=boundaries,
        )

    def _apply_window_coalition(
        self,
        instance: np.ndarray,
        boundaries: list[tuple[int, int]],
        coalition: np.ndarray,
        window_baseline: np.ndarray,
    ) -> np.ndarray:
        """
        Construct a perturbed instance from a binary window coalition.

        Active windows (``coalition[w] == True``) keep their original values.
        Masked windows are replaced by ``window_baseline[start:end]``, which
        is the same reference for every coalition -- coalition-independent
        masking is required so that the value function v(z) is linear in z,
        as assumed by Kernel SHAP.

        Parameters
        ----------
        instance : np.ndarray, shape (T, F)
        boundaries : list[tuple[int, int]]
        coalition : np.ndarray, shape (M,), dtype bool
        window_baseline : np.ndarray, shape (T, F)
            Fixed reference used for every masked window; typically the
            dataset mean or the instance temporal mean.

        Returns
        -------
        np.ndarray, shape (T, F)
        """
        perturbed = instance.copy()
        for w, (start, end) in enumerate(boundaries):
            if not coalition[w]:
                perturbed[start:end] = window_baseline[start:end]
        return perturbed

    # ------------------------------------------------------------------
    # Feature-mode internals
    # ------------------------------------------------------------------

    def _explain_feature_mode(
        self,
        instance: np.ndarray,
        boundaries: list[tuple[int, int]],
        feature_names: list[str],
        dataset_mean: np.ndarray,
    ) -> FeatureExplanation:
        """
        Run Kernel-SHAP with *(window, feature)* pairs as atomic features.

        Each coalition z in {0,1}^{M*F} indicates which (window, feature)
        combinations are active.  Inactive atoms are replaced by the
        dataset-mean value at the corresponding (timestep, feature) position
        (see :py:meth:`_apply_feature_coalition`).

        Parameters
        ----------
        dataset_mean : np.ndarray, shape (T, F)
            Per-timestep, per-feature mean computed from the background dataset.
        """
        T, F = instance.shape
        M = len(boundaries)
        n_atoms = M * F  # total atomic features

        # Base value: all atoms inactive (replaced by dataset mean everywhere)
        full_baseline = self._apply_feature_coalition(
            instance, boundaries, np.zeros(n_atoms, dtype=bool), dataset_mean
        )
        base_value = float(self.predict_fn(full_baseline[None])[0])

        # Sample coalitions (includes all-zeros and all-ones as anchors)
        Z, coalitions = self._sample_coalitions(n_atoms, self.n_perturbations)

        perturbed = np.stack(
            [
                self._apply_feature_coalition(instance, boundaries, c, dataset_mean)
                for c in coalitions
            ],
            axis=0,
        )
        fx = self.predict_fn(perturbed)

        sizes = coalitions.sum(axis=1)
        weights = _kernel_shap_weights(n_atoms, sizes)
        phi_flat = _weighted_least_squares_shap(Z, fx, weights, base_value)

        # Reshape phi from (M*F,) -> (M, F)
        phi = phi_flat.reshape(M, F)

        return FeatureExplanation(
            shap_values=phi,
            base_value=base_value,
            instance=instance,
            segment_boundaries=boundaries,
            feature_names=feature_names,
        )

    def _apply_feature_coalition(
        self,
        instance: np.ndarray,
        boundaries: list[tuple[int, int]],
        coalition: np.ndarray,
        dataset_mean: np.ndarray,
    ) -> np.ndarray:
        """
        Construct a perturbed instance from a binary (window, feature) coalition.

        Coalition vector ordering::

            [w0_f0, w0_f1, ..., w0_fF-1, w1_f0, ..., wM-1_fF-1]

        Active atoms keep original values; masked atoms are replaced by
        ``dataset_mean[start:end, f]`` -- the background-dataset mean for that
        feature over the window's timesteps.

        Parameters
        ----------
        dataset_mean : np.ndarray, shape (T, F)
        """
        perturbed = instance.copy()
        atom = 0
        for w, (start, end) in enumerate(boundaries):
            for f in range(instance.shape[1]):
                if not coalition[atom]:
                    perturbed[start:end, f] = dataset_mean[start:end, f]
                atom += 1
        return perturbed

    # ------------------------------------------------------------------
    # Shared utilities
    # ------------------------------------------------------------------

    def _sample_coalitions(
        self,
        n_features: int,
        n_samples: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Sample binary coalitions and prepend the all-off / all-on anchors.

        Sampling strategy
        -----------------
        After log-space normalisation the per-coalition Kernel SHAP weight is
        effectively non-zero *only* for the two extreme sizes::

            w_norm(k=1)   = 1.0
            w_norm(k=2)   ~= 0.015   (for M=68)
            w_norm(k>=5)   ~= 0       (underflows even in float64)
            w_norm(k=M-1) = 1.0

        Pure stratified sampling (draw sizes proportional to total-class weight) still
        misses the extreme sizes for large M: with M=68 and n=512, expected
        k=1 samples per feature ~= 0.80, leaving ~45 % of features with
        **zero** direct measurements.  The WLS then defaults to the
        minimum-norm efficiency-satisfying solution phi_j = Delta / M -- uniformly
        flat.

        Fix: **basis-first sampling**.

        1. Include every k=1 coalition (one per feature) and every k=M-1
           coalition (one per absent feature) explicitly -- 2 M coalitions.
           This guarantees each feature has at least one direct measurement.
        2. Fill the remaining budget with stratified random sampling over the
           *inner* sizes 2 ... M-2.  Those samples carry very small WLS weight
           (< 2 %) but provide additional interaction signal.

        Returns
        -------
        Z : np.ndarray, shape (n_samples+2, n_features), dtype float
        coalitions : np.ndarray, shape (n_samples+2, n_features), dtype bool
        """
        M = n_features
        all_off = np.zeros((1, M), dtype=bool)
        all_on  = np.ones( (1, M), dtype=bool)

        if M <= 1:
            random_z = self.rng.integers(0, 2, size=(n_samples, M)).astype(bool)
        else:
            # ------------------------------------------------------------------
            # Phase 1 - basis: all k=1 and all k=M-1 coalitions.
            # np.eye gives one active feature per row; its complement gives M-1.
            # ------------------------------------------------------------------
            sz1  = np.eye(M, dtype=bool)            # (M, M)
            szM1 = np.logical_not(sz1)              # (M, M)
            basis_all = np.vstack([sz1, szM1])      # (2M, M)

            n_basis = min(2 * M, n_samples)
            if n_basis < 2 * M:
                # Budget smaller than 2M -- randomly pick a subset.
                idx = self.rng.choice(2 * M, size=n_basis, replace=False)
                basis = basis_all[idx]
            else:
                basis = basis_all                   # full 2M basis rows

            # ------------------------------------------------------------------
            # Phase 2 - supplementary: stratified random over inner sizes.
            # ------------------------------------------------------------------
            n_extra = n_samples - n_basis
            if n_extra > 0:
                # Inner sizes: 2 ... M-2 (avoid 1 and M-1, already in basis).
                # Fall back to 1 ... M-1 for tiny M where the range is empty.
                if M >= 4:
                    inner = np.arange(2, M - 1, dtype=float)
                else:
                    inner = np.arange(1, M, dtype=float)

                iw = (M - 1) / (inner * (M - inner))
                iw /= iw.sum()

                ss = self.rng.choice(
                    inner.astype(int), size=n_extra, replace=True, p=iw
                )
                extra = np.zeros((n_extra, M), dtype=bool)
                for i, sz in enumerate(ss):
                    active = self.rng.choice(M, size=int(sz), replace=False)
                    extra[i, active] = True

                random_z = np.vstack([basis, extra])
            else:
                random_z = basis

        coalitions = np.concatenate([all_off, all_on, random_z], axis=0)
        Z = coalitions.astype(float)
        return Z, coalitions

    def _resolve_feature_names(self, n_features: int) -> list[str]:
        """Return stored names or auto-generate ``['f0', 'f1', ...]``."""
        if self._feature_names is not None:
            if len(self._feature_names) != n_features:
                warnings.warn(
                    f"feature_names has {len(self._feature_names)} entries "
                    f"but the instance has {n_features} features. "
                    "Auto-generating names.",
                    stacklevel=3,
                )
                return [f"f{i}" for i in range(n_features)]
            return self._feature_names
        return [f"f{i}" for i in range(n_features)]

    # ------------------------------------------------------------------
    # Input validation
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_instance(instance: np.ndarray) -> None:
        if instance.ndim != 2:
            raise ValueError(
                f"instance must be 2-D (T, F), got shape {instance.shape}."
            )
        if instance.shape[0] < 2:
            raise ValueError("instance must have at least 2 time steps.")

    @staticmethod
    def _validate_boundaries(
        boundaries: list[tuple[int, int]],
        T: int,
    ) -> None:
        if not boundaries:
            raise ValueError("segment_boundaries must not be empty.")
        for i, (s, e) in enumerate(boundaries):
            if s < 0 or e > T or s >= e:
                raise ValueError(
                    f"Boundary [{i}] = ({s}, {e}) is invalid for T={T}."
                )
        # Detect overlaps by sorting and checking that each end <= next start.
        sorted_bounds = sorted(boundaries)
        for i in range(len(sorted_bounds) - 1):
            if sorted_bounds[i][1] > sorted_bounds[i + 1][0]:
                raise ValueError(
                    f"Boundaries overlap: {sorted_bounds[i]} and "
                    f"{sorted_bounds[i + 1]}."
                )

    @staticmethod
    def _coerce_dataset(dataset: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Convert dataset to ``(N, T, F)`` float array."""
        if isinstance(dataset, pd.DataFrame):
            # Expect MultiIndex (instance_id, timestep); sort timesteps within
            # each group so that row order inside a group matches the time axis.
            try:
                groups = [
                    grp.sort_index(level=1).values
                    for _, grp in dataset.groupby(level=0, sort=True)
                ]
            except Exception as exc:
                raise ValueError(
                    "DataFrame must have a two-level MultiIndex (instance_id, timestep)."
                ) from exc
            if not groups:
                raise ValueError("DataFrame contains no instances.")
            timestep_counts = {g.shape[0] for g in groups}
            if len(timestep_counts) > 1:
                raise ValueError(
                    "All instances must have the same number of timesteps; "
                    f"found lengths: {sorted(timestep_counts)}."
                )
            return np.stack(groups, axis=0).astype(float)

        arr = np.asarray(dataset, dtype=float)
        if arr.ndim != 3:
            raise ValueError(
                f"dataset must be 3-D (N, T, F), got shape {arr.shape}."
            )
        return arr
