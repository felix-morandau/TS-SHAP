"""
visualization.py
================
Matplotlib-based plotting functions for WindowExplanation, FeatureExplanation,
and GlobalExplanation objects produced by TimeSeriesSHAPExplainer.

Public functions
----------------
* plot_local_window      – bar chart of window-level φ + time series subplot
* plot_local_feature     – heatmap of (window, feature) φ + time series subplot
* plot_global_window     – ranked horizontal bars of mean |φ| per window
* plot_global_feature    – heatmap of global mean |φ| per (window, feature)
* plot_timestep_shap     – WindowSHAP-style dual-axis: φ bars + observed signal
* plot_segmented_series  – raw time series with window shading, no Shapley values

Each public function returns a ``matplotlib.figure.Figure`` suitable for
inline Jupyter rendering.  All figures include:
* A main attribution plot (bar chart or heatmap).
* A subplot beneath showing the original time series with vertical shaded
  bands marking each window boundary.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure

from .explainer import WindowExplanation, FeatureExplanation, GlobalExplanation

# Union type used in signatures below
_LocalExp = WindowExplanation | FeatureExplanation


# ---------------------------------------------------------------------------
# Internal palette
# ---------------------------------------------------------------------------

_POS_COLOR  = "#d62728"   # red  – positive Shapley contribution
_NEG_COLOR  = "#1f77b4"   # blue – negative Shapley contribution
_BAND_ALPHA = 0.18
_BAND_COLORS = ["#aec7e8", "#ffbb78"]   # alternating window shading


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _win_label(w: int, start: int, end: int) -> str:
    return f"W{w} [{start},{end})"


def _add_ts_ax(
    ax: plt.Axes,
    instance: np.ndarray,
    boundaries: list[tuple[int, int]],
) -> None:
    """
    Render the time series with alternating window shading on *ax*.

    All F features are overlaid as thin semi-transparent lines.  Since the
    MIMIC-III pipeline normalises features to [0, 1], all lines share the
    same axis scale and remain readable at 17 features.
    """
    T, F = instance.shape
    t = np.arange(T)

    # Alternating window bands
    for w, (start, end) in enumerate(boundaries):
        ax.axvspan(start, end - 0.5, alpha=_BAND_ALPHA,
                   color=_BAND_COLORS[w % len(_BAND_COLORS)], zorder=0)
        mid = (start + end - 1) / 2.0
        ax.text(mid, 0.97, f"W{w}",
                transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7, color="#555555")

    # Window boundary lines (skip the very first boundary at t=0)
    for w, (start, _) in enumerate(boundaries):
        if start > 0:
            ax.axvline(start, color="gray", linestyle="--",
                       linewidth=0.7, alpha=0.5)

    # Feature lines
    cmap = plt.cm.tab20
    colors = cmap(np.linspace(0, 1, max(F, 1)))
    for f in range(F):
        ax.plot(t, instance[:, f], color=colors[f % 20],
                alpha=0.45, linewidth=0.8)

    ax.set_xlim(-0.5, T - 0.5)
    ax.set_ylim(-0.05, 1.10)
    ax.set_xlabel("Timestep", fontsize=8)
    ax.set_ylabel("Normalised value", fontsize=8)
    ax.set_title("Original time series (all features)", fontsize=8)
    ax.tick_params(labelsize=7)


def _mean_instance(
    local_explanations: list[WindowExplanation | FeatureExplanation],
) -> np.ndarray:
    """Return the mean of all instances stored in a list of local explanations."""
    return np.mean([e.instance for e in local_explanations], axis=0)


# ---------------------------------------------------------------------------
# Public plotting functions
# ---------------------------------------------------------------------------

def plot_local_window(exp: WindowExplanation, title: str = "") -> Figure:
    """
    Bar chart of window-level Shapley values for a single instance.

    Parameters
    ----------
    exp : WindowExplanation
        Output of ``TimeSeriesSHAPExplainer.explain_instance(..., mode='window')``.
    title : str, optional
        Figure suptitle.

    Returns
    -------
    matplotlib.figure.Figure
    """
    boundaries = exp.segment_boundaries
    M = len(boundaries)
    phi = exp.shap_values

    fig, (ax_main, ax_ts) = plt.subplots(
        2, 1,
        figsize=(max(8, M * 1.8 + 2), 9),
        gridspec_kw={"height_ratios": [3, 1.5]},
    )
    fig.suptitle(title or "Local Window Explanation",
                 fontsize=13, fontweight="bold", y=1.01)

    # --- Bar chart ---
    x_pos  = np.arange(M)
    labels = [_win_label(w, s, e) for w, (s, e) in enumerate(boundaries)]
    colors = [_POS_COLOR if v >= 0 else _NEG_COLOR for v in phi]

    bars = ax_main.bar(x_pos, phi, color=colors,
                       edgecolor="black", linewidth=0.6, zorder=3)
    ax_main.axhline(0, color="black", linestyle="--",
                    linewidth=1.0, alpha=0.7, zorder=2)

    # Annotate bars with φ value
    y_pad = (phi.max() - phi.min()) * 0.02 + 1e-9
    for bar, val in zip(bars, phi):
        ha = "center"
        va = "bottom" if val >= 0 else "top"
        y  = val + (y_pad if val >= 0 else -y_pad)
        ax_main.text(bar.get_x() + bar.get_width() / 2,
                     y, f"{val:.4f}", ha=ha, va=va, fontsize=9)

    ax_main.set_xticks(x_pos)
    ax_main.set_xticklabels(labels, fontsize=10)
    ax_main.set_xlabel("Window", fontsize=11)
    ax_main.set_ylabel("Shapley φ", fontsize=11)
    ax_main.set_title(
        f"Window Shapley values   (base value = {exp.base_value:.4f})",
        fontsize=11,
    )
    ax_main.legend(handles=[
        mpatches.Patch(facecolor=_POS_COLOR, label="Positive contribution"),
        mpatches.Patch(facecolor=_NEG_COLOR, label="Negative contribution"),
    ], fontsize=9)

    # --- Time series ---
    _add_ts_ax(ax_ts, exp.instance, boundaries)

    fig.tight_layout()
    return fig


def plot_local_feature(exp: FeatureExplanation, title: str = "") -> Figure:
    """
    Heatmap of (window × feature) Shapley values for a single instance.

    Parameters
    ----------
    exp : FeatureExplanation
        Output of ``TimeSeriesSHAPExplainer.explain_instance(..., mode='feature')``.
    title : str, optional
        Figure suptitle.

    Returns
    -------
    matplotlib.figure.Figure
    """
    boundaries    = exp.segment_boundaries
    M, F          = exp.shap_values.shape
    feature_names = exp.feature_names
    row_labels    = [_win_label(w, s, e) for w, (s, e) in enumerate(boundaries)]

    fig, (ax_main, ax_ts) = plt.subplots(
        2, 1,
        figsize=(max(14, F * 0.95 + 2), 11),
        gridspec_kw={"height_ratios": [4, 1.5]},
    )
    fig.suptitle(title or "Local Feature Explanation",
                 fontsize=13, fontweight="bold")

    # Diverging colormap centred at 0
    vabs = max(np.abs(exp.shap_values).max(), 1e-8)
    im   = ax_main.imshow(
        exp.shap_values, aspect="auto",
        cmap="RdBu_r", vmin=-vabs, vmax=vabs,
    )

    # Cell annotations
    for w in range(M):
        for f in range(F):
            val = exp.shap_values[w, f]
            text_color = "white" if abs(val) > 0.6 * vabs else "black"
            ax_main.text(f, w, f"{val:.3f}", ha="center", va="center",
                         fontsize=7, color=text_color)

    ax_main.set_xticks(np.arange(F))
    ax_main.set_xticklabels(feature_names, rotation=45, ha="right", fontsize=8)
    ax_main.set_yticks(np.arange(M))
    ax_main.set_yticklabels(row_labels, fontsize=9)
    ax_main.set_xlabel("Feature", fontsize=11)
    ax_main.set_ylabel("Window", fontsize=11)
    ax_main.set_title(
        f"(Window, Feature) Shapley φ   (base = {exp.base_value:.4f})",
        fontsize=11,
    )
    fig.colorbar(im, ax=ax_main, label="Shapley φ", fraction=0.02, pad=0.02)

    _add_ts_ax(ax_ts, exp.instance, boundaries)

    fig.tight_layout()
    return fig


def plot_global_window(exp: GlobalExplanation, title: str = "") -> Figure:
    """
    Horizontal bar chart of global mean |φ| per window, ranked descending.

    Parameters
    ----------
    exp : GlobalExplanation
        Output of ``TimeSeriesSHAPExplainer.explain_global(..., mode='window')``.
    title : str, optional
        Figure suptitle.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if exp.mode != "window":
        raise ValueError(
            "plot_global_window requires a window-mode GlobalExplanation "
            f"(got mode='{exp.mode}')."
        )

    boundaries = exp.local_explanations[0].segment_boundaries
    M          = len(exp.global_shap)
    labels     = [_win_label(w, s, e) for w, (s, e) in enumerate(boundaries)]

    # Sort ascending so the highest bar is at the top of the horizontal chart
    order = np.argsort(exp.global_shap)

    fig, (ax_main, ax_ts) = plt.subplots(
        2, 1,
        figsize=(10, 8),
        gridspec_kw={"height_ratios": [3, 1.5]},
    )
    fig.suptitle(title or "Global Window Explanation",
                 fontsize=13, fontweight="bold")

    y_pos = np.arange(M)
    ax_main.barh(
        y_pos, exp.global_shap[order],
        xerr=exp.std_shap[order],
        color="steelblue", edgecolor="black", linewidth=0.5,
        error_kw=dict(ecolor="black", capsize=5, linewidth=1.2),
    )
    ax_main.set_yticks(y_pos)
    ax_main.set_yticklabels([labels[i] for i in order], fontsize=10)
    ax_main.set_xlabel("Mean |φ|", fontsize=11)
    ax_main.set_ylabel("Window", fontsize=11)
    ax_main.set_title("Global mean |Shapley| per window (ranked)", fontsize=11)
    ax_main.axvline(0, color="black", linewidth=0.8)

    mean_inst = _mean_instance(exp.local_explanations)
    _add_ts_ax(ax_ts, mean_inst, boundaries)

    fig.tight_layout()
    return fig


def plot_global_feature(exp: GlobalExplanation, title: str = "") -> Figure:
    """
    Heatmap of global mean |φ| per (window, feature) pair.

    Each cell is annotated as ``"mean ± std"``.

    Parameters
    ----------
    exp : GlobalExplanation
        Output of ``TimeSeriesSHAPExplainer.explain_global(..., mode='feature')``.
    title : str, optional
        Figure suptitle.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if exp.mode != "feature":
        raise ValueError(
            "plot_global_feature requires a feature-mode GlobalExplanation "
            f"(got mode='{exp.mode}')."
        )

    boundaries    = exp.local_explanations[0].segment_boundaries
    M, F          = exp.global_shap.shape
    feature_names = exp.feature_names
    row_labels    = [_win_label(w, s, e) for w, (s, e) in enumerate(boundaries)]
    vmax          = max(exp.global_shap.max(), 1e-8)

    fig, (ax_main, ax_ts) = plt.subplots(
        2, 1,
        figsize=(max(14, F * 0.95 + 2), 11),
        gridspec_kw={"height_ratios": [4, 1.5]},
    )
    fig.suptitle(title or "Global Feature Explanation",
                 fontsize=13, fontweight="bold")

    im = ax_main.imshow(
        exp.global_shap, aspect="auto",
        cmap="YlOrRd", vmin=0, vmax=vmax,
    )

    # Cell annotations: "mean\n±std"
    for w in range(M):
        for f in range(F):
            mean_v = exp.global_shap[w, f]
            std_v  = exp.std_shap[w, f]
            text_color = "white" if mean_v > 0.60 * vmax else "black"
            ax_main.text(
                f, w,
                f"{mean_v:.2f}\n±{std_v:.2f}",
                ha="center", va="center",
                fontsize=6.5, color=text_color,
            )

    ax_main.set_xticks(np.arange(F))
    ax_main.set_xticklabels(feature_names, rotation=45, ha="right", fontsize=8)
    ax_main.set_yticks(np.arange(M))
    ax_main.set_yticklabels(row_labels, fontsize=9)
    ax_main.set_xlabel("Feature", fontsize=11)
    ax_main.set_ylabel("Window", fontsize=11)
    ax_main.set_title("Global mean |Shapley φ| per (window, feature)", fontsize=11)
    fig.colorbar(im, ax=ax_main, label="mean |φ|", fraction=0.02, pad=0.02)

    mean_inst = _mean_instance(exp.local_explanations)
    _add_ts_ax(ax_ts, mean_inst, boundaries)

    fig.tight_layout()
    return fig


def plot_timestep_shap(
    exp: _LocalExp,
    feature_idx: int = 0,
    title: str = "",
) -> Figure:
    """
    WindowSHAP-style dual-axis plot for a single instance.

    Shapley values are broadcast to the timestep level (every timestep within
    window *w* receives φ[w] for a ``WindowExplanation``, or φ[w, feature_idx]
    for a ``FeatureExplanation``) and drawn as a bar chart on the left axis.
    The raw signal for *feature_idx* is overlaid as a line on the right axis,
    matching the style of the original WindowSHAP paper figure.

    This plot is most useful for **local explanations** — it lets you see
    exactly *when* in the recording the model's attribution concentrates,
    read against the actual clinical signal at that moment.

    Parameters
    ----------
    exp : WindowExplanation or FeatureExplanation
        Local explanation for a single instance.
    feature_idx : int, default 0
        Index of the feature whose raw signal to overlay on the right axis.
        For ``WindowExplanation`` the bars already summarise all features per
        window; for ``FeatureExplanation`` the bars show only this feature's
        per-window attribution.
    title : str, optional
        Figure title.

    Returns
    -------
    matplotlib.figure.Figure
    """
    boundaries = exp.segment_boundaries
    T, F       = exp.instance.shape

    # Expand φ to timestep resolution
    phi_ts = np.zeros(T)
    if isinstance(exp, WindowExplanation):
        for w, (start, end) in enumerate(boundaries):
            phi_ts[start:end] = exp.shap_values[w]
    else:
        if feature_idx >= F:
            raise ValueError(
                f"feature_idx={feature_idx} out of range for F={F} features."
            )
        for w, (start, end) in enumerate(boundaries):
            phi_ts[start:end] = exp.shap_values[w, feature_idx]

    obs = exp.instance[:, feature_idx]
    t   = np.arange(T)

    if isinstance(exp, FeatureExplanation) and exp.feature_names:
        feat_label = exp.feature_names[feature_idx]
    else:
        feat_label = f"f{feature_idx}"

    fig, ax1 = plt.subplots(figsize=(13, 5))

    # Shapley bars (left axis)
    bar_colors = [_POS_COLOR if v >= 0 else _NEG_COLOR for v in phi_ts]
    ax1.bar(t, phi_ts, color=bar_colors, alpha=0.85, width=0.9, zorder=2)
    ax1.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5, zorder=1)

    for _, (start, _end) in enumerate(boundaries):
        if start > 0:
            ax1.axvline(start, color="gray", linestyle=":",
                        linewidth=0.9, alpha=0.55, zorder=1)

    ax1.set_xlabel("Time steps", fontsize=11)
    ax1.set_ylabel("Shapley values", fontsize=11)
    ax1.set_xlim(-0.5, T - 0.5)

    # Observed signal (right axis)
    ax2 = ax1.twinx()
    ax2.plot(t, obs, color="black", linewidth=1.3, label="Observed data", zorder=3)
    ax2.set_ylabel("Observed data values", fontsize=11)

    legend_handles = [
        mpatches.Patch(facecolor=_NEG_COLOR, label="Negative Shapley values"),
        mpatches.Patch(facecolor=_POS_COLOR, label="Positive Shapley values"),
        plt.Line2D([0], [0], color="black", linewidth=1.3, label="Observed data"),
    ]
    ax1.legend(handles=legend_handles, loc="upper right", fontsize=9)

    ax1.set_title(
        title or f"Observed values and contribution scores — {feat_label}",
        fontsize=12, fontweight="bold",
    )
    fig.tight_layout()
    return fig


def plot_segmented_series(
    instance: np.ndarray,
    boundaries: list[tuple[int, int]],
    feature_names: list[str] | None = None,
    title: str = "",
) -> Figure:
    """
    Plot a multivariate time series with window segmentation — no Shapley values.

    Each window is shaded with an alternating background colour and labelled
    with its index and timestep range.  All F features are overlaid as thin
    lines; since normalised MIMIC-III data lives in [0, 1] the axes stay
    readable even at 17 features.

    Parameters
    ----------
    instance : np.ndarray, shape (T, F)
        A single normalised time series instance.
    boundaries : list[tuple[int, int]]
        Window boundaries in slice convention ``[(start, end), …]``.
    feature_names : list[str] | None, optional
        Names for the F features; auto-generated ``['f0', …]`` if omitted.
    title : str, optional
        Figure title.

    Returns
    -------
    matplotlib.figure.Figure
    """
    T, F   = instance.shape
    t      = np.arange(T)
    names  = feature_names or [f"f{f}" for f in range(F)]
    colors = plt.cm.tab20(np.linspace(0, 1, max(F, 1)))

    fig, ax = plt.subplots(figsize=(13, 5))

    for w, (start, end) in enumerate(boundaries):
        ax.axvspan(start, end - 0.5,
                   alpha=_BAND_ALPHA + 0.05,
                   color=_BAND_COLORS[w % len(_BAND_COLORS)], zorder=0)
        mid = (start + end - 1) / 2.0
        ax.text(mid, 0.98,
                f"W{w}\n[{start},{end})",
                transform=ax.get_xaxis_transform(),
                ha="center", va="top",
                fontsize=9, fontweight="bold", color="#333333")

    for w, (start, _end) in enumerate(boundaries):
        if start > 0:
            ax.axvline(start, color="gray", linestyle="--",
                       linewidth=1.0, alpha=0.6, zorder=1)

    for f in range(F):
        ax.plot(t, instance[:, f], color=colors[f % 20],
                alpha=0.75, linewidth=1.1, label=names[f], zorder=2)

    ax.set_xlim(-0.5, T - 0.5)
    ax.set_ylim(-0.05, 1.10)
    ax.set_xlabel("Timestep", fontsize=11)
    ax.set_ylabel("Normalised value", fontsize=11)
    ax.set_title(title or "Segmented time series", fontsize=13, fontweight="bold")

    ax.legend(
        loc="upper left", bbox_to_anchor=(1.01, 1.0),
        fontsize=7, ncol=1, framealpha=0.8,
        title="Features", title_fontsize=8,
    )

    fig.tight_layout()
    return fig


def plot_timestep_heatmap(
    phi_tf: np.ndarray,
    boundaries: list[tuple[int, int]],
    feature_names: list[str],
    title: str = "",
    ax: plt.Axes | None = None,
    vmax: float | None = None,
) -> Figure:
    """
    Heatmap of timestep-resolution (T, F) SHAP values.

    Renders a diverging ``RdBu_r`` heatmap (features on the y-axis, time on
    the x-axis) and marks segment boundaries as dashed vertical lines.
    Suitable for comparing custom SHAP explanations with WindowSHAP, which
    natively produces ``(T, F)`` arrays.

    Parameters
    ----------
    phi_tf : np.ndarray, shape (T, F)
        Timestep-resolution SHAP values.  Typically produced by
        :func:`expand_to_timesteps` or taken directly from a WindowSHAP
        ``shap_values()`` call.
    boundaries : list of (int, int)
        Window boundaries in slice convention ``[(start, end), …]``, used
        to draw dashed vertical separator lines.
    feature_names : list[str]
        Names for the F features displayed on the y-axis.
    title : str, optional
        Axes title.
    ax : matplotlib.axes.Axes | None, optional
        If provided, draw into this axes and return its parent figure.
        If ``None``, a new figure is created.
    vmax : float | None, optional
        Symmetric colour-scale limit.  Defaults to ``max(|phi_tf|)``.

    Returns
    -------
    matplotlib.figure.Figure
    """
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(13, max(4, len(feature_names) * 0.55 + 1)))
    else:
        fig = ax.get_figure()

    lim = vmax if vmax is not None else (np.abs(phi_tf).max() or 1e-6)
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)

    im = ax.imshow(
        phi_tf.T,
        aspect="auto",
        cmap="RdBu_r",
        norm=norm,
        origin="upper",
        interpolation="nearest",
    )

    for s, _ in boundaries:
        if s > 0:
            ax.axvline(s - 0.5, color="black", lw=1.2, ls="--")

    ax.set_yticks(range(len(feature_names)))
    ax.set_yticklabels(feature_names, fontsize=7)
    ax.set_xlabel("Hour", fontsize=10)
    if title:
        ax.set_title(title, fontsize=10, fontweight="bold")

    plt.colorbar(im, ax=ax, shrink=0.7, label="SHAP")

    if own_fig:
        fig.tight_layout()
    return fig
