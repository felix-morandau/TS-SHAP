"""
ts_shap_explainer.py
====================
Custom model-agnostic Kernel-SHAP framework for multivariate time series data.

Design pillars
--------------
* **Model-agnostic**: the model is accessed exclusively through a ``predict_fn``
  callable that maps (n_samples, T, F) arrays → (n_samples,) scalars.
* **Decoupled segmentation**: segment boundaries arrive as pre-computed indices
  produced by an external segmentation module (see ``segmentation.py``).
* **Dynamic linear baselines**: for every (window, feature) pair the baseline is
  the straight line connecting the first and last value of that segment.
* **Two explanation modes**:
  - *window*  – entire windows treated as super-features.
  - *feature* – individual (window, feature) pairs treated as atomic features.
* **Global aggregation**: local Shapley values from multiple instances per window
  are pooled into a single global explanation array.
"""

from __future__ import annotations

import itertools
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
        The model output when all windows are replaced by their baselines,
        i.e. the 'empty-coalition' prediction.
    instance : np.ndarray, shape (T, F)
        The original time series instance that was explained.
    segment_boundaries : list[tuple[int, int]]
        ``[(start0, end0), (start1, end1), …]`` defining each window.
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
        The model output when every (window, feature) is replaced by its
        linear baseline.
    instance : np.ndarray, shape (T, F)
        The original time series instance that was explained.
    segment_boundaries : list[tuple[int, int]]
        ``[(start0, end0), …]`` defining each window.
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


# ---------------------------------------------------------------------------
# Baseline helper
# ---------------------------------------------------------------------------

def _linear_baseline(segment: np.ndarray) -> np.ndarray:
    """
    Compute the linear-interpolation baseline for a single segment.

    For a segment of length ``L`` and ``F`` features, the baseline for
    feature ``f`` is the straight line from ``segment[0, f]`` to
    ``segment[-1, f]``.

    Parameters
    ----------
    segment : np.ndarray, shape (L, F)
        Raw values for a single window.

    Returns
    -------
    baseline : np.ndarray, shape (L, F)
        Linear baseline values.
    """
    L, F = segment.shape
    if L == 1:
        return segment.copy()

    t = np.linspace(0.0, 1.0, L)                        # (L,)
    start = segment[0]                                   # (F,)
    end   = segment[-1]                                  # (F,)
    # broadcast: t[:, None] * (end - start)[None, :] + start[None, :]
    baseline = start[None, :] + t[:, None] * (end - start)[None, :]
    return baseline                                       # (L, F)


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
    weights = np.empty(len(coalition_sizes), dtype=float)
    large = 1e6  # anchor weight for boundary conditions

    for i, sz in enumerate(coalition_sizes):
        if sz == 0 or sz == M:
            weights[i] = large
        else:
            binom = _log_binom(M, sz)
            log_w = (
                np.log(M - 1)
                - binom
                - np.log(sz)
                - np.log(M - sz)
            )
            weights[i] = np.exp(log_w)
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

    Minimises  Σ_i  w_i · (φ·z_i − (f(x_i) − v(∅)))²
    subject to Σ_j φ_j = f(x) − v(∅)  (efficiency axiom).

    Uses the closed-form WLS normal equations with a ridge regulariser
    (λ = 1e-6) for numerical stability.

    Parameters
    ----------
    Z : np.ndarray, shape (N, M)
        Binary coalition matrix (1 = feature present, 0 = replaced).
    fx : np.ndarray, shape (N,)
        Model predictions for each coalition.
    weights : np.ndarray, shape (N,)
        Kernel SHAP weights.
    base_value : float
        Model prediction with all features replaced (v(∅)).

    Returns
    -------
    phi : np.ndarray, shape (M,)
        Shapley value estimates.
    """
    y = fx - base_value                  # centred targets
    W = np.diag(weights)

    # WLS normal equations:  (Z^T W Z + λI) φ = Z^T W y
    ZtW = Z.T @ W
    A = ZtW @ Z + 1e-6 * np.eye(Z.shape[1])
    b = ZtW @ y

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
        auto-generated as ``['f0', 'f1', …]``.

    Examples
    --------
    >>> explainer = TimeSeriesSHAPExplainer(predict_fn=my_model.predict,
    ...                                     n_perturbations=256,
    ...                                     random_state=42)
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
    ) -> None:
        if not callable(predict_fn):
            raise TypeError("`predict_fn` must be callable.")
        if n_perturbations < 2:
            raise ValueError("`n_perturbations` must be ≥ 2.")
        if instances_per_window < 1:
            raise ValueError("`instances_per_window` must be ≥ 1.")

        self.predict_fn = predict_fn
        self.n_perturbations = n_perturbations
        self.instances_per_window = instances_per_window
        self.rng = np.random.default_rng(random_state)
        self._feature_names: list[str] | None = feature_names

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
            Pre-computed window boundaries as ``[(start, end), …]`` where
            *end* is **exclusive** (Python slice convention).  Produced by
            the external segmentation module.
        mode : {'window', 'feature'}, default 'window'
            - ``'window'``:  treat each window as one super-feature.
            - ``'feature'``: treat each (window, feature) pair as one
              atomic feature.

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
            return self._explain_feature_mode(instance, boundaries, feature_names)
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

        n_windows = len(boundaries)
        total_samples = n_windows * self.instances_per_window

        # Sample instance indices (with replacement when dataset is small)
        replace = total_samples > N
        idx = self.rng.choice(N, size=total_samples, replace=replace)

        local_explanations: list[WindowExplanation | FeatureExplanation] = []
        for i in idx:
            exp = self.explain_instance(X[i], boundaries, mode=mode)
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

        Each coalition z ∈ {0,1}^M (M = number of windows) defines which
        windows are 'active'.  Inactive windows are replaced by their
        per-feature linear baselines.
        """
        T, F = instance.shape
        M = len(boundaries)

        # Pre-compute all linear baselines  (one per window, shape (L_w, F))
        baselines = self._compute_all_baselines(instance, boundaries)

        # Build the fully-baseline version (used for base_value)
        full_baseline = self._apply_window_coalition(
            instance, boundaries, baselines, coalition=np.zeros(M, dtype=bool)
        )
        base_value = float(self.predict_fn(full_baseline[None])[0])

        # Sample coalitions
        Z, coalitions = self._sample_coalitions(M, self.n_perturbations)

        # Build perturbed instances and query the model
        perturbed = np.stack(
            [
                self._apply_window_coalition(instance, boundaries, baselines, c)
                for c in coalitions
            ],
            axis=0,
        )  # (N, T, F)
        fx = self.predict_fn(perturbed)  # (N,)

        # Kernel SHAP weights
        sizes = coalitions.sum(axis=1)
        weights = _kernel_shap_weights(M, sizes)

        # Solve for φ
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
        baselines: list[np.ndarray],
        coalition: np.ndarray,
    ) -> np.ndarray:
        """
        Construct a perturbed instance from a binary window coalition.

        Active windows (coalition[w] == 1) keep original values.
        Inactive windows are replaced by their linear baseline.
        """
        perturbed = instance.copy()
        for w, (start, end) in enumerate(boundaries):
            if not coalition[w]:
                perturbed[start:end] = baselines[w]
        return perturbed

    # ------------------------------------------------------------------
    # Feature-mode internals
    # ------------------------------------------------------------------

    def _explain_feature_mode(
        self,
        instance: np.ndarray,
        boundaries: list[tuple[int, int]],
        feature_names: list[str],
    ) -> FeatureExplanation:
        """
        Run Kernel-SHAP with *(window, feature)* pairs as atomic features.

        Each coalition z ∈ {0,1}^{M·F} indicates which (window, feature)
        combinations are active.  Inactive ones are replaced by the
        corresponding slice of the linear baseline.
        """
        T, F = instance.shape
        M = len(boundaries)
        n_atoms = M * F  # total atomic features

        baselines = self._compute_all_baselines(instance, boundaries)

        # Base value: all atoms inactive
        full_baseline = self._apply_feature_coalition(
            instance, boundaries, baselines,
            coalition=np.zeros(n_atoms, dtype=bool),
        )
        base_value = float(self.predict_fn(full_baseline[None])[0])

        # Sample coalitions
        Z, coalitions = self._sample_coalitions(n_atoms, self.n_perturbations)

        perturbed = np.stack(
            [
                self._apply_feature_coalition(instance, boundaries, baselines, c)
                for c in coalitions
            ],
            axis=0,
        )
        fx = self.predict_fn(perturbed)

        sizes = coalitions.sum(axis=1)
        weights = _kernel_shap_weights(n_atoms, sizes)
        phi_flat = _weighted_least_squares_shap(Z, fx, weights, base_value)

        # Reshape φ from (M*F,) → (M, F)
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
        baselines: list[np.ndarray],
        coalition: np.ndarray,
    ) -> np.ndarray:
        """
        Construct a perturbed instance from a binary (window, feature) coalition.

        The coalition vector is ordered as::

            [w0_f0, w0_f1, …, w0_fF, w1_f0, …, wM_fF]

        Active atoms keep original values; inactive atoms get the linear
        baseline value for that specific (window, feature) position.
        """
        T, F = instance.shape
        M = len(boundaries)
        perturbed = instance.copy()
        atom = 0
        for w, (start, end) in enumerate(boundaries):
            for f in range(F):
                if not coalition[atom]:
                    perturbed[start:end, f] = baselines[w][:, f]
                atom += 1
        return perturbed

    # ------------------------------------------------------------------
    # Shared utilities
    # ------------------------------------------------------------------

    def _compute_all_baselines(
        self,
        instance: np.ndarray,
        boundaries: list[tuple[int, int]],
    ) -> list[np.ndarray]:
        """Return a list of linear baseline arrays, one per window."""
        return [
            _linear_baseline(instance[start:end])
            for start, end in boundaries
        ]

    def _sample_coalitions(
        self,
        n_features: int,
        n_samples: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Sample random binary coalitions and append boundary conditions.

        Boundary conditions (all-zeros and all-ones) are always included
        to anchor the weighted regression.

        Returns
        -------
        Z : np.ndarray, shape (n_samples+2, n_features), dtype float
        coalitions : np.ndarray, shape (n_samples+2, n_features), dtype bool
        """
        # Random coalitions
        random_z = self.rng.integers(0, 2, size=(n_samples, n_features)).astype(bool)

        # Boundary conditions
        all_off = np.zeros((1, n_features), dtype=bool)
        all_on  = np.ones( (1, n_features), dtype=bool)

        coalitions = np.concatenate([all_off, all_on, random_z], axis=0)
        Z = coalitions.astype(float)
        return Z, coalitions

    def _resolve_feature_names(self, n_features: int) -> list[str]:
        """Return stored names or auto-generate ``['f0', 'f1', …]``."""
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

    @staticmethod
    def _coerce_dataset(dataset: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Convert dataset to (N, T, F) float array."""
        if isinstance(dataset, pd.DataFrame):
            # Expect MultiIndex (instance_id, timestep)
            try:
                arr = np.stack(
                    [grp.values for _, grp in dataset.groupby(level=0)],
                    axis=0,
                )
            except Exception as exc:
                raise ValueError(
                    "DataFrame must have a two-level MultiIndex (instance, timestep)."
                ) from exc
            return arr.astype(float)
        arr = np.asarray(dataset, dtype=float)
        if arr.ndim != 3:
            raise ValueError(
                f"dataset must be 3-D (N, T, F), got shape {arr.shape}."
            )
        return arr