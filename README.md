# ts-shap

Model-agnostic **Kernel-SHAP explainer for multivariate time series**, built as a bachelor's thesis project.

The library attributes prediction importance to time windows and/or individual *(window, feature)* pairs for any black-box model that accepts `(batch, T, F)` inputs.

---

## Installation

```bash
git clone https://github.com/your-username/ts-shap.git
cd ts-shap
pip install -e .
```

For running the benchmark notebooks (requires TensorFlow + extra dependencies):

```bash
pip install -e ".[benchmark]"
```

---

## Quick start

```python
from ts_shap import TimeSeriesSHAPExplainer, PELTSegmentation, expand_to_timesteps

# 1. Compute per-instance segment boundaries
seg = PELTSegmentation(model='l2', pen=0.5)
boundaries = seg.segment(ts)            # ts shape: (T, F)

# 2. Build explainer (predict_fn: (N, T, F) -> (N,))
explainer = TimeSeriesSHAPExplainer(
    predict_fn=model.predict,
    n_perturbations=512,
    background_dataset=X_train,
    random_state=42,
)

# 3. Local explanation
exp = explainer.explain_instance(ts, boundaries, mode='feature')
# exp.shap_values shape: (n_windows, F)

# 4. Project to timestep resolution for metric evaluation
phi_ts = expand_to_timesteps(exp)       # shape: (T, F)
```

---

## Repository layout

```
ts_shap/                    Core library (installable package)
  explainer.py              Kernel-SHAP solver, coalition sampling, dataclasses
  segmentation.py           Segmentation strategies (Uniform, PELT, Slope, …)
  metrics.py                Faithfulness metrics (perturbation ratio, deletion AUC, …)
  visualization.py          Matplotlib helpers for all explanation types

benchmarks/                 Benchmark utilities — not part of the library
  loaders.py                Dataset loaders (MIMIC-III, UCI HAR, ETTh1, PhysioNet)
  adapters.py               Unified (N,T,F)→(N,T,F) wrappers for 7 SHAP methods

notebooks/                  Experiment notebooks
  full_method_comparison.ipynb     7-method × 4-dataset benchmark
  pelt_vs_windowshap_comparison.ipynb  Earlier 2-method study

tests/                      Smoke tests
  test_segmentation.py
  test_explainer.py
  test_metrics.py

IMPLEMENTATION.md           Architecture deep-dive for developers
NOTEBOOK_REVIEW.md          Code-review report for full_method_comparison.ipynb
```

---

## Library overview

### Segmentation (`ts_shap.segmentation`)

Five strategies, all returning `[(start, end), ...]` in exclusive-end convention:

| Class | Description |
|---|---|
| `UniformSegmentation(window_size)` | Fixed-width windows |
| `PELTSegmentation(model, pen)` | Exact changepoint detection via `ruptures` |
| `ChangepointSegmentation(changepoints)` | Caller-supplied breakpoints |
| `SlopeChangeSegmentation(threshold)` | Derivative-based |
| `RollingStdSegmentation(window, threshold)` | Variance-shift detection |

### Explainer (`ts_shap.explainer`)

`TimeSeriesSHAPExplainer` supports two explanation modes:

- **`mode='window'`** — one Shapley value per window (super-feature)
- **`mode='feature'`** — one Shapley value per *(window, feature)* atom

Key design: a **fixed dataset-mean baseline** instead of marginal integration over a background distribution. This requires one model call per coalition batch (vs 50+ for marginal SHAP), enabling a ~200× speed-up over WindowSHAP on long time series.

For variable-boundary global explanations (e.g. PELT where `M_i` differs per instance), use `explain_global_adaptive`.

### Metrics (`ts_shap.metrics`)

All functions accept `phi_tf_batch` of shape `(N, T, F)`:

| Function | Description |
|---|---|
| `perturbation_ratio` | Loss ratio after flipping top-importance atoms |
| `sequence_ratio` | Loss ratio after replacing top-importance timesteps |
| `deletion_auc` | Area under progressive-deletion degradation curve |
| `faithfulness_cosine` | Cosine similarity to ground-truth importance mask |
| `runtime_seconds` | Wall-clock time for N explanations |

### Visualization (`ts_shap.visualization`)

```python
from ts_shap import plot_local_feature, plot_timestep_heatmap

fig = plot_local_feature(exp, feature_names=['HR', 'SpO2', ...])
fig = plot_timestep_heatmap(phi_ts, boundaries, feature_names)
```

---

## Benchmark datasets

The `benchmarks/loaders.py` module loads four datasets used in the comparison study. Each requires external data or downloads automatically:

| Dataset | Task | T | F | Source |
|---|---|---|---|---|
| Synthetic MIMIC-III | Binary classification | 48 | 6 | MIMIC-III (manual download) |
| UCI HAR | 6-class classification | 128 | 9 | Auto-downloaded |
| ETTh1 | Regression | 96 | 7 | Auto-downloaded |
| PhysioNet 2012 | Binary classification | 48 | 37 | PhysioNet (manual download) |

---

## Running the benchmark

```bash
jupyter notebook notebooks/full_method_comparison.ipynb
```

Results are cached under `notebooks/cache/` (MD5-keyed pickles). Re-run from Section 5 onward to regenerate figures without recomputing explanations.

---

## Citation

```bibtex
@thesis{morandau2026tsshap,
  title  = {Custom Kernel-SHAP for Multivariate Time Series Explanation},
  author = {Morandau, Felix},
  year   = {2026},
  school = {},
  type   = {Bachelor's thesis},
}
```

---

## License

MIT
