"""
segmentation.py
===============
Decoupled segmentation strategies for multivariate time series.

Each strategy exposes a single ``segment(series)`` method that returns a list
of ``(start, end)`` boundary tuples in Python slice convention (end exclusive).
These boundaries are passed directly to :class:`TimeSeriesSHAPExplainer`.

Available strategies
--------------------
* :class:`UniformSegmentation`       -- equal-width windows.
* :class:`ChangepointSegmentation`   -- user-supplied changepoint indices.
* :class:`SlopeChangeSegmentation`   -- simple derivative-based detection.
* :class:`RollingStdSegmentation`    -- variance-shift detection.
* :class:`PELTSegmentation`          -- PELT via ``ruptures`` (adaptive, data-driven).
* :func:`boundaries_from_changepoints` -- utility: convert raw indices to tuples.
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Public utility
# ---------------------------------------------------------------------------

def boundaries_from_changepoints(
    changepoints: Sequence[int],
    T: int,
    include_endpoints: bool = True,
) -> list[tuple[int, int]]:
    """
    Convert a list of changepoint indices into ``(start, end)`` boundary tuples.

    Parameters
    ----------
    changepoints : sequence of int
        Indices where segment breaks occur.  These are treated as the *start*
        of a new segment (i.e. the last index of the previous segment is
        ``cp - 1``).
    T : int
        Total length of the time series.
    include_endpoints : bool, default True
        If ``True``, the very first (0) and last (T) boundaries are added
        automatically; otherwise the caller must include them.

    Returns
    -------
    list[tuple[int, int]]
        Sorted, non-overlapping boundary pairs.

    Examples
    --------
    >>> boundaries_from_changepoints([30, 70], T=100)
    [(0, 30), (30, 70), (70, 100)]
    """
    cps = sorted(set(changepoints))
    if include_endpoints:
        cps = sorted({0, T, *cps})
    boundaries = [(cps[i], cps[i + 1]) for i in range(len(cps) - 1)]
    return [(s, e) for s, e in boundaries if s < e]


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class BaseSegmentation(ABC):
    """Abstract base class for all segmentation strategies."""

    @abstractmethod
    def segment(self, series: np.ndarray) -> list[tuple[int, int]]:
        """
        Compute segment boundaries for a single time series.

        Parameters
        ----------
        series : np.ndarray, shape (T,) or (T, F)
            The time series to segment.  Multivariate series are reduced to
            a single representative signal (e.g. mean across features) for
            detection purposes.

        Returns
        -------
        list[tuple[int, int]]
            Boundary pairs ``(start, end)`` in slice convention.
        """

    # Convenience: reduce multivariate → univariate for detection
    @staticmethod
    def _to_univariate(series: np.ndarray) -> np.ndarray:
        arr = np.asarray(series, dtype=float)
        if arr.ndim == 2:
            return arr.mean(axis=1)
        if arr.ndim == 1:
            return arr
        raise ValueError(f"Expected 1-D or 2-D series, got shape {arr.shape}.")


# ---------------------------------------------------------------------------
# Concrete strategies
# ---------------------------------------------------------------------------

class UniformSegmentation(BaseSegmentation):
    """
    Divide the time series into fixed-width, non-overlapping windows.

    Parameters
    ----------
    window_size : int
        Number of time steps per window.  If ``T`` is not divisible by
        ``window_size`` the last window absorbs the remainder.
    min_window_size : int, default 2
        Minimum allowed window size.  Trailing windows smaller than this are
        merged with the previous one.

    Examples
    --------
    >>> seg = UniformSegmentation(window_size=20)
    >>> seg.segment(np.zeros((100, 3)))
    [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100)]
    """

    def __init__(self, window_size: int, min_window_size: int = 2) -> None:
        if window_size < 1:
            raise ValueError("`window_size` must be ≥ 1.")
        self.window_size = window_size
        self.min_window_size = min_window_size

    def segment(self, series: np.ndarray) -> list[tuple[int, int]]:
        T = np.asarray(series).shape[0]
        boundaries: list[tuple[int, int]] = []
        start = 0
        while start < T:
            end = min(start + self.window_size, T)
            boundaries.append((start, end))
            start = end

        # Merge tiny trailing window
        if len(boundaries) > 1:
            last_s, last_e = boundaries[-1]
            if (last_e - last_s) < self.min_window_size:
                prev_s, _ = boundaries[-2]
                boundaries = boundaries[:-2] + [(prev_s, last_e)]

        return boundaries


class ChangepointSegmentation(BaseSegmentation):
    """
    Accept externally supplied changepoint indices (e.g. from ``ruptures``).

    This is the primary interface between an external CPD library and the
    SHAP explainer.

    Parameters
    ----------
    changepoints : sequence of int
        Indices marking the *start* of each new segment.  0 and T are added
        automatically.

    Examples
    --------
    >>> seg = ChangepointSegmentation(changepoints=[25, 60])
    >>> seg.segment(np.zeros((100, 3)))
    [(0, 25), (25, 60), (60, 100)]
    """

    def __init__(self, changepoints: Sequence[int]) -> None:
        self.changepoints = list(changepoints)

    def segment(self, series: np.ndarray) -> list[tuple[int, int]]:
        T = np.asarray(series).shape[0]
        return boundaries_from_changepoints(self.changepoints, T)


class SlopeChangeSegmentation(BaseSegmentation):
    """
    Detect windows via abrupt changes in the local slope (first derivative).

    A new segment boundary is placed wherever the absolute discrete derivative
    exceeds ``threshold`` standard deviations of the mean derivative.

    Parameters
    ----------
    threshold : float, default 2.0
        Z-score threshold applied to ``|Δy|`` for boundary detection.
    min_segment_length : int, default 5
        Minimum number of time steps between two consecutive boundaries.
        Candidates are accepted greedily left-to-right; any candidate within
        ``min_segment_length`` steps of the most recently accepted boundary
        is discarded.

    Notes
    -----
    For multivariate input the mean across features is used for detection.
    """

    def __init__(
        self,
        threshold: float = 2.0,
        min_segment_length: int = 5,
    ) -> None:
        if threshold <= 0:
            raise ValueError("`threshold` must be positive.")
        self.threshold = threshold
        self.min_segment_length = max(min_segment_length, 2)

    def segment(self, series: np.ndarray) -> list[tuple[int, int]]:
        y = self._to_univariate(series)
        T = len(y)

        dy = np.abs(np.diff(y))                          # (T-1,)
        mu, sigma = dy.mean(), dy.std()

        if sigma < 1e-12:
            warnings.warn(
                "SlopeChangeSegmentation: nearly constant series; "
                "returning a single window.",
                stacklevel=2,
            )
            return [(0, T)]

        # Candidate changepoints (offset by 1 because diff shifts index)
        candidates = np.where(dy > mu + self.threshold * sigma)[0] + 1

        # Enforce minimum segment length
        filtered: list[int] = []
        prev = 0
        for cp in candidates:
            if cp - prev >= self.min_segment_length:
                filtered.append(cp)
                prev = cp

        return boundaries_from_changepoints(filtered, T)


class RollingStdSegmentation(BaseSegmentation):
    """
    Detect variance-shift boundaries using a rolling standard deviation.

    A boundary is placed where the ratio between the rolling std at time *t*
    and a trailing reference std exceeds ``ratio_threshold``.

    Parameters
    ----------
    window : int, default 10
        Rolling window size for computing local variance.
    ratio_threshold : float, default 1.5
        A change is flagged when ``std_local / std_reference > ratio_threshold``.
    min_segment_length : int, default 5
        Minimum gap between consecutive boundaries.
    """

    def __init__(
        self,
        window: int = 10,
        ratio_threshold: float = 1.5,
        min_segment_length: int = 5,
    ) -> None:
        self.window = window
        self.ratio_threshold = ratio_threshold
        self.min_segment_length = max(min_segment_length, 2)

    def segment(self, series: np.ndarray) -> list[tuple[int, int]]:
        y = self._to_univariate(series)
        T = len(y)

        if T < 2 * self.window:
            warnings.warn(
                "RollingStdSegmentation: series too short for window size; "
                "returning a single window.",
                stacklevel=2,
            )
            return [(0, T)]

        # Compute rolling std using a simple strided approach (exactly `window` elements)
        roll_std = np.array(
            [y[max(0, i - self.window + 1): i + 1].std() for i in range(T)]
        )

        # Reference: expanding std up to each point
        ref_std = np.array([y[: i + 1].std() + 1e-12 for i in range(T)])

        ratio = roll_std / ref_std
        candidates_raw = np.where(ratio > self.ratio_threshold)[0].tolist()

        filtered: list[int] = []
        prev = 0
        for cp in candidates_raw:
            if cp - prev >= self.min_segment_length and cp not in (0, T):
                filtered.append(cp)
                prev = cp

        return boundaries_from_changepoints(filtered, T)


class PELTSegmentation(BaseSegmentation):
    """
    Changepoint detection via PELT (Pruned Exact Linear Time).

    Uses the ``ruptures`` library to find optimal segment boundaries by
    minimising a cost function plus a per-changepoint penalty.  Unlike the
    fixed-width strategies, PELT adapts to the signal: boundaries are placed
    where the statistical structure of the time series actually changes, not
    at arbitrary calendar intervals.

    Parameters
    ----------
    model : str, default ``'rbf'``
        Cost function passed to ``ruptures.Pelt``.  Common choices:

        * ``'l2'``  -- piecewise-constant mean (fast, linear in T).
        * ``'rbf'`` -- kernel-based, captures nonlinear distributional shifts.
        * ``'l1'``  -- robust to outliers.

    pen : float, default 3.0
        Penalty added per additional changepoint.  Higher values produce
        fewer, wider segments.  Tune for the typical series length and the
        desired number of windows; a good starting range for ICU time series
        of 48 hourly measurements is 1.0--5.0.
    min_size : int, default 4
        Minimum number of timesteps per segment (passed directly to
        ``ruptures``).  Prevents spuriously short windows that the SHAP
        regression cannot reliably explain.
    jump : int, default 1
        Subsampling factor (``ruptures`` parameter).  Values > 1 speed up
        detection at the cost of changepoint resolution.

    Raises
    ------
    ImportError
        If ``ruptures`` is not installed.

    Examples
    --------
    >>> seg = PELTSegmentation(model='rbf', pen=3.0, min_size=4)
    >>> seg.segment(patient_ts)      # patient_ts shape (48, 17)
    [(0, 18), (18, 35), (35, 48)]
    """

    def __init__(
        self,
        model: str = 'rbf',
        pen: float = 3.0,
        min_size: int = 4,
        jump: int = 1,
    ) -> None:
        self.model = model
        self.pen = pen
        self.min_size = max(min_size, 2)
        self.jump = jump

    def segment(self, series: np.ndarray) -> list[tuple[int, int]]:
        try:
            import ruptures as rpt
        except ImportError as exc:
            raise ImportError(
                "PELTSegmentation requires the 'ruptures' package. "
                "Install it with:  pip install ruptures"
            ) from exc

        arr = np.asarray(series, dtype=float)
        if arr.ndim == 1:
            arr = arr[:, None]
        T = arr.shape[0]

        algo = rpt.Pelt(
            model=self.model,
            min_size=self.min_size,
            jump=self.jump,
        ).fit(arr)

        try:
            # ruptures returns end-exclusive breakpoints, always ending with T.
            # e.g. [20, 35, 48] -> segments [0,20), [20,35), [35,48).
            breakpoints = algo.predict(pen=self.pen)
        except Exception as exc:
            warnings.warn(
                f"PELTSegmentation: ruptures failed ({exc}); "
                "returning a single window.",
                stacklevel=2,
            )
            return [(0, T)]

        # Strip the trailing T; treat remaining points as segment starts.
        changepoints = breakpoints[:-1]
        if not changepoints:
            return [(0, T)]

        return boundaries_from_changepoints(changepoints, T)