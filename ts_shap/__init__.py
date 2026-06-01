"""
ts_shap
=======
Model-agnostic Kernel-SHAP explainer for multivariate time series.

Quick start
-----------
>>> from ts_shap import TimeSeriesSHAPExplainer, UniformSegmentation
>>> seg = UniformSegmentation(window_size=8)
>>> boundaries = seg.segment(ts)                          # (T, F) array
>>> explainer = TimeSeriesSHAPExplainer(predict_fn, n_perturbations=512)
>>> exp = explainer.explain_instance(ts, boundaries, mode='feature')
>>> exp.shap_values.shape                                 # (n_windows, F)
"""

from ts_shap.explainer import (
    TimeSeriesSHAPExplainer,
    WindowExplanation,
    FeatureExplanation,
    GlobalExplanation,
    AdaptiveGlobalExplanation,
    expand_to_timesteps,
)
from ts_shap.segmentation import (
    UniformSegmentation,
    ChangepointSegmentation,
    SlopeChangeSegmentation,
    RollingStdSegmentation,
    PELTSegmentation,
    boundaries_from_changepoints,
)
from ts_shap.visualization import (
    plot_local_window,
    plot_local_feature,
    plot_global_window,
    plot_global_feature,
    plot_timestep_shap,
    plot_segmented_series,
    plot_timestep_heatmap,
)
from ts_shap.metrics import (
    bce_loss,
    perturbation_ratio,
    sequence_ratio,
    deletion_auc,
    runtime_seconds,
    faithfulness_cosine,
    aggregate_scores,
)

__all__ = [
    # Core explainer
    "TimeSeriesSHAPExplainer",
    "WindowExplanation",
    "FeatureExplanation",
    "GlobalExplanation",
    "AdaptiveGlobalExplanation",
    "expand_to_timesteps",
    # Segmentation
    "UniformSegmentation",
    "ChangepointSegmentation",
    "SlopeChangeSegmentation",
    "RollingStdSegmentation",
    "PELTSegmentation",
    "boundaries_from_changepoints",
    # Visualization
    "plot_local_window",
    "plot_local_feature",
    "plot_global_window",
    "plot_global_feature",
    "plot_timestep_shap",
    "plot_segmented_series",
    "plot_timestep_heatmap",
    # Metrics
    "bce_loss",
    "perturbation_ratio",
    "sequence_ratio",
    "deletion_auc",
    "runtime_seconds",
    "faithfulness_cosine",
    "aggregate_scores",
]
