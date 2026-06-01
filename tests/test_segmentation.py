"""Smoke tests for ts_shap.segmentation."""

import numpy as np
import pytest

from ts_shap.segmentation import (
    UniformSegmentation,
    ChangepointSegmentation,
    SlopeChangeSegmentation,
    RollingStdSegmentation,
    PELTSegmentation,
    boundaries_from_changepoints,
)

T, F = 48, 3
RNG = np.random.default_rng(0)
TS = RNG.standard_normal((T, F)).astype(np.float32)


def _check_boundaries(bounds, T):
    """Assert that boundaries tile [0, T) exactly without gaps or overlap."""
    assert len(bounds) >= 1
    assert bounds[0][0] == 0
    assert bounds[-1][1] == T
    for i in range(len(bounds) - 1):
        assert bounds[i][1] == bounds[i + 1][0], "gap or overlap in boundaries"
    for s, e in bounds:
        assert s < e, "empty window"


def test_uniform_segmentation_exact():
    seg = UniformSegmentation(window_size=8)
    bounds = seg.segment(TS)
    _check_boundaries(bounds, T)
    assert len(bounds) == T // 8


def test_uniform_segmentation_remainder():
    seg = UniformSegmentation(window_size=7)
    bounds = seg.segment(TS)
    _check_boundaries(bounds, T)


def test_changepoint_segmentation():
    seg = ChangepointSegmentation(changepoints=[12, 30])
    bounds = seg.segment(TS)
    _check_boundaries(bounds, T)
    assert len(bounds) == 3


def test_slope_change_segmentation():
    seg = SlopeChangeSegmentation(threshold=0.01, min_segment_length=4)
    bounds = seg.segment(TS)
    _check_boundaries(bounds, T)


def test_rolling_std_segmentation():
    seg = RollingStdSegmentation(window=5, ratio_threshold=0.5, min_segment_length=4)
    bounds = seg.segment(TS)
    _check_boundaries(bounds, T)


def test_pelt_segmentation():
    pytest.importorskip("ruptures")
    seg = PELTSegmentation(model="l2", pen=0.5, min_size=4)
    bounds = seg.segment(TS)
    _check_boundaries(bounds, T)


def test_boundaries_from_changepoints():
    bounds = boundaries_from_changepoints([10, 25], T=T)
    assert bounds == [(0, 10), (10, 25), (25, T)]


def test_boundaries_from_changepoints_empty():
    bounds = boundaries_from_changepoints([], T=T)
    assert bounds == [(0, T)]
