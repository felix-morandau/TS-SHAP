# IMPLEMENTATION.md

End-to-end walkthrough of the CustomExplainer library as it exists today.
Covers all `src/` modules, the shared GRU model factory, and the benchmark
notebook `notebooks/full_method_comparison.ipynb`. Written for the engineer
who built it — no hand-holding on SHAP theory, every non-obvious decision
explained at the call-site level.

---

## 0. Repository layout

```
CustomExplainer/
├── src/
│   ├── __init__.py             public API re-exports
│   ├── ts_shap_explainer.py    core Kernel-SHAP solver + dataclasses
│   ├── segmentation.py         boundary computation strategies
│   ├── visualization.py        Matplotlib helpers for explanation objects
│   ├── metrics.py              model-agnostic evaluation metrics
│   ├── datasets.py             dataset loaders + GRU model factory
│   └── explainer_adapters.py   adapter wrappers for all 7 methods
├── notebooks/
│   ├── full_method_comparison.ipynb   main benchmark (7 methods × 4 datasets)
│   ├── pelt_vs_windowshap_comparison.ipynb   earlier two-method study
│   ├── cache/                  MD5-keyed pickle cache + results.parquet
│   ├── models/                 trained GRU weights (.h5)
│   ├── data/                   raw dataset files (UCI HAR zip, MIMIC CSVs, …)
│   └── figures/                saved PNGs from the benchmark
├── IMPLEMENTATION.md           this file
├── NOTEBOOK_REVIEW.md          code-review report for full_method_comparison.ipynb
└── D:/Facultate/An4/Licenta/WindowSHAP/   external WindowSHAP repo (added to sys.path)
```

External dependencies (not vendored): `numpy`, `pandas`, `ruptures`,
`tensorflow/keras`, `matplotlib`. WindowSHAP and TimeSHAP are imported from
local paths added to `sys.path` in the notebook preamble.

---

## 1. Segmentation (`src/segmentation.py`)

All strategies share `BaseSegmentation` (ABC) with one abstract method:

```python
def segment(self, series: np.ndarray) -> list[tuple[int, int]]:
    ...
```

Returns `[(start, end), ...]` in **exclusive-end slice convention**.

### Concrete strategies

| Class | Key parameters | How it works |
|---|---|---|
| `UniformSegmentation` | `window_size` | Fixed-width windows; final window absorbs remainder |
| `ChangepointSegmentation` | `changepoints` | Caller-supplied indices (e.g. from external ruptures call) |
| `SlopeChangeSegmentation` | `threshold`, `min_size` | Derivative-based; splits where gradient magnitude exceeds threshold |
| `RollingStdSegmentation` | `window`, `threshold`, `min_size` | Splits where rolling std crosses threshold |
| `PELTSegmentation` | `model='l2'`, `pen=0.5`, `min_size=4` | Wraps `ruptures.Pelt`; multivariate, exact O(N) |

### PELTSegmentation detail

`segment(ts)` where `ts` is `(T, F)`:

1. `rpt.Pelt(model='l2', min_size=4, jump=1).fit(arr)` — PELT keeps the full
   `(T, F)` array, unlike slope/std strategies that collapse to a univariate
   signal.
2. `algo.predict(pen=0.5)` returns break-end indices always ending in `T`,
   e.g. `[8, 21, 35, 48]`. Strip the trailing `T`.
3. `boundaries_from_changepoints([8, 21, 35]) → [(0,8), (8,21), (21,35), (35,48)]`.

**Why `model='l2'` and `pen=0.5`?** L2 cost is O(T) per segment evaluation
and models piecewise-constant mean across all features jointly. `pen=0.5` was
tuned empirically to produce ~6 segments on 48-timestep ICU series, preventing
both collapse to M=1 and over-segmentation.

`boundaries_from_changepoints(changepoints, T=None)` is a module-level utility
that converts a list of end-exclusive breakpoint indices into boundary tuples.

---

## 2. Core Kernel-SHAP solver (`src/ts_shap_explainer.py`)

### 2.1 Data containers

```python
@dataclass WindowExplanation:
    shap_values: np.ndarray      # (M,)   — one φ per window
    base_value: float
    instance: np.ndarray         # (T, F)
    segment_boundaries: list[tuple[int, int]]

@dataclass FeatureExplanation:
    shap_values: np.ndarray      # (M, F)  — one φ per (window, feature) atom
    base_value: float
    instance: np.ndarray
    segment_boundaries: list[tuple[int, int]]

@dataclass GlobalExplanation:
    shap_values: np.ndarray      # (M, F) or (M,) averaged |φ|
    feature_names: list[str]
    segment_boundaries: list[tuple[int, int]]
    n_instances: int

@dataclass AdaptiveGlobalExplanation:
    phi_timestep: np.ndarray     # (N, T, F) — per-instance timestep-space SHAP
    global_mean: np.ndarray      # (T, F)    — mean |φ| across instances
    feature_mean: np.ndarray     # (F,)      — mean |φ| collapsed over time
    instance_indices: np.ndarray # (N,)
    feature_names: list[str]
```

`AdaptiveGlobalExplanation` is the output of `explain_global_adaptive` and is
the only container that handles variable-boundary global explanations (needed
for PELT, where `M_i` differs per instance).

### 2.2 `expand_to_timesteps`

Module-level function that bridges window-space SHAP `(M, F)` to timestep
space `(T, F)` using Nayebi et al. Eq. 5 amortisation:

```python
def expand_to_timesteps(
    explanation: FeatureExplanation | np.ndarray,
    boundaries: list[tuple[int, int]] | None = None,
    T: int | None = None,
) -> np.ndarray:          # (T, F)
```

For each window `(s, e)`: `out[s:e] = phi[w] / (e - s)`.

- If given a `FeatureExplanation`: infers `T`, `boundaries`, `phi` from the
  object. Raises `ValueError` if caller also passes `boundaries` or `T`.
- If given a raw `np.ndarray (M, F)`: both `boundaries` and `T` are required.

**Consequence of the amortisation**: a long segment with the same φ contributes
less per timestep than a short segment with equal φ. This systematically
favours methods that produce short, sharp segments in per-timestep metrics.
Worth noting in any thesis comparison.

### 2.3 `TimeSeriesSHAPExplainer`

Constructor:

```python
TimeSeriesSHAPExplainer(
    predict_fn,
    n_perturbations=256,
    background_dataset=None,   # (N_bg, T, F) — required for feature mode
    random_state=42,
)
```

Key methods:

| Method | Returns |
|---|---|
| `explain_instance(ts, boundaries, mode)` | `WindowExplanation` or `FeatureExplanation` |
| `explain_global(dataset, boundaries, mode, n_instances_per_window)` | `GlobalExplanation` |
| `explain_global_adaptive(dataset, segmentation_fn, n_instances, mode, verbose)` | `AdaptiveGlobalExplanation` |

### 2.4 `explain_instance` internals

Routes to `_explain_window_mode` or `_explain_feature_mode` based on `mode`.
Below is the feature-mode path (used by every adapter in the benchmark):

**Step 1 — base value**

```python
all_zero_coalition = np.zeros(M * F, dtype=bool)
baseline_ts = _apply_feature_coalition(ts, boundaries, all_zero_coalition, dataset_mean)
base_value = predict_fn(baseline_ts[None])[0]
```

With all bits off, every atom is replaced with `dataset_mean[s:e, f]`. The
result is the dataset-mean time series — prediction on the mean patient. This
is a **fixed-reference** (single-reference) baseline, not marginal.

**Step 2 — coalition sampling (basis-first)**

`_sample_coalitions(n_atoms, n_perturbations)` returns `(n_perturbations+2, n_atoms)`:

1. Prepend all-off and all-on anchors.
2. Include the full `2*n_atoms` basis coalitions (one atom on; one atom off).
3. Fill remaining budget with stratified samples from inner coalition sizes,
   weighted by Kernel SHAP weights.

Basis-first is necessary for large `n_atoms`: at `M*F = 4*6 = 24`, pure
stratified sampling with `n=512` gives ~21 samples per size; at `M*F = 128*9 =
1152` (UCI HAR, per-timestep), the inner sizes are impractically large. The
basis guarantee ensures every atom has at least one direct measurement.

**Step 3 — batched perturbation**

All `(n_perturbations+2)` coalitions are stacked and passed to `predict_fn` as
a single batch — one Keras call per instance. This is the primary source of the
speed advantage over WindowSHAP.

**Step 4 — WLS solve**

```python
weights = _kernel_shap_weights(M=n_atoms, sizes=coalition_sizes)
# boundary rows get weight=1e6
A = (Z * w[:, None]).T @ Z + 1e-6 * I
b = (Z * w[:, None]).T @ y
phi = np.linalg.solve(A, b)   # fallback: lstsq on singular A
```

λ=1e-6 ridge regulariser is small enough not to distort the `1e6` boundary
anchor. `phi` shape `(n_atoms,)` is reshaped to `(M, F)`.

### 2.5 `explain_global_adaptive`

```python
def explain_global_adaptive(
    self, dataset, segmentation_fn, n_instances=None,
    mode='feature', verbose=False,
) -> AdaptiveGlobalExplanation:
```

For each sampled instance: calls `segmentation_fn(ts)` → per-instance bounds,
then `explain_instance(ts, bounds, mode)` → `FeatureExplanation`, then
`expand_to_timesteps(exp)` → `(T, F)`. Stacks results into `(N, T, F)`.

`mode='window'` raises `NotImplementedError` (window-space shapes are
incompatible across variable-length boundaries).

This replaces the manual per-instance for-loop that the earlier notebook
hand-rolled.

---

## 3. Visualization (`src/visualization.py`)

All functions return `matplotlib.figure.Figure`.

| Function | Input | Output |
|---|---|---|
| `plot_local_window(exp, title)` | `WindowExplanation` | Bar chart φ per window + time series underlay |
| `plot_local_feature(exp, feature_names, title)` | `FeatureExplanation` | Heatmap (M×F) + time series underlay |
| `plot_global_window(exp, title)` | `GlobalExplanation` | Ranked horizontal bars |
| `plot_global_feature(exp, feature_names, title)` | `GlobalExplanation` | Heatmap of mean |φ| |
| `plot_timestep_shap(phi_ts, series, feature_names, title)` | `(T, F), (T, F)` | Dual-axis: SHAP bars + observed signal |
| `plot_segmented_series(series, boundaries, title)` | `(T, F), list` | Raw time series with window shading |
| `plot_timestep_heatmap(phi_tf, boundaries, feature_names, title, ax, vmax)` | `(T, F)` | Diverging RdBu_r heatmap with boundary markers |

`plot_timestep_heatmap` uses `TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)`
from `matplotlib.colors`. Features on y-axis, timesteps on x-axis. Dashed
vertical lines mark each segment boundary start `> 0`.

---

## 4. Evaluation metrics (`src/metrics.py`)

All batch functions expect `phi_tf_batch` of shape `(N, T, F)`.

### `perturbation_ratio(X, y, phi_tf_batch, predict_fn, top_p, task)`

For each instance: identify atoms (timestep, feature) whose absolute SHAP
exceeds the `top_p`-th percentile. Flip those atoms to `X[n, :, f].max() −
X[n, t, f]` (complement within the instance's own feature range). Return
`task_loss(perturbed) / task_loss(original) × 100`.

**Key subtlety**: `top_p=0.90` means the 90th percentile threshold → only
atoms in the top 10% are flipped. Higher ratio = better explanation quality
(perturbation of important atoms causes larger prediction change).

### `sequence_ratio(X, y, phi_tf_batch, predict_fn, top_p, task)`

Same logic but unit of perturbation is an entire timestep (all features).
Important timesteps are identified by summed `|φ|` across features. Replacement
value is the instance's own temporal mean `X[n].mean(axis=0)` — gentler than
the complement flip, which is why sequence_ratio clusters near 100% for all
methods while perturbation_ratio differentiates them.

### `deletion_auc(X, y, phi_tf_batch, predict_fn, task, n_steps, background)`

Progressively deletes top-k% atoms (k from 5% to 50% in `n_steps` steps),
replacing with `background[t, f]` (or instance temporal mean if `background`
is None). Returns `(auc, deletion_fracs, losses)`. AUC computed by trapezoidal
rule. Higher AUC = larger degradation = better explanation.

### `faithfulness_cosine(phi_tf_batch, ground_truth_importance)`

Mean cosine similarity between SHAP values and a binary importance mask. Only
meaningful on synthetic datasets where the generating process specifies which
atoms drove the label. Returns `np.nan` when `ground_truth_importance=None`.

### `runtime_seconds(explainer_fn, X_sample, n_instances)`

Wall-clock time for `n_instances` explanations. Returns `(total_elapsed,
per_instance)`.

### `aggregate_scores(scores)`

Drop NaN rows from a score array; return `(mean, stderr, n)`.

### `_task_loss` (internal)

Routes to MSE (regression) or BCE (binary) or NLL (multiclass) based on
`task` string and output shape.

---

## 5. Dataset loaders (`src/datasets.py`)

### Shared contract

All loaders return a dict:

```python
{
    'name': str,
    'task': 'classification' | 'regression',
    'X_train': np.ndarray,   # (N_train, T, F)
    'X_val':   np.ndarray,
    'X_test':  np.ndarray,
    'y_train': np.ndarray,
    'y_val':   np.ndarray,
    'y_test':  np.ndarray,
    'feature_names': list[str],
    'T': int, 'F': int, 'n_classes': int,
    'predict_fn': callable,   # (N, T, F) → (N,) or (N, K)
    'model_path': str,
}
```

### Shared GRU architecture (`build_gru_model`)

All four datasets use the same architecture: `GRU(70) → Dense(40, relu) →
Dropout(0.4) → Dense(10, relu) → Dropout(0.4) → task head`. Task heads:

- Binary classification: `Dense(1, sigmoid)`, loss=`binary_crossentropy`
- Multiclass: `Dense(K, softmax)`, loss=`sparse_categorical_crossentropy`
- Regression: `Dense(1, linear)`, loss=`mse`

### `_load_or_train(model_path, build_fn, X_tr, y_tr, X_val, y_val, …)`

Central model-lifecycle function:

1. If `model_path` exists: load with `compile=False` then manually recompile
   (avoids `keras.metrics.mse` deserialisation errors across Keras versions).
2. Otherwise: call `build_fn()`, train for up to 150 epochs with
   `EarlyStopping(patience=10)`, save as `.h5`.

The `compile=False` + manual recompile pattern is critical for reproducibility
across TF 2.x minor versions.

### `load_synthetic_mimic(data_dir, model_dir)`

**Dataset**: MIMIC-III 6-vital binary mortality, T=48, F=6.

**Own cache** at `notebooks/cache/mimic3_benchmark.npz` (data) and
`notebooks/cache/mimic3_chartevents_6feat.parquet` (raw measurements). If the
NPZ exists it is loaded directly; otherwise the full pipeline runs.

**Vitals extracted**: heart rate (211), SBP (51), SpO₂ (646), temperature
(678/679 with Fahrenheit→Celsius), respiratory rate (618/615), GCS motor
(454).

**Path resolution**: if `data_dir` lacks `ADMISSIONS.csv`, tries
`data_dir / 'mimic III dataset'` as fallback.

**Split**: subject-level 70/15/15 stratified split. Min-max normalisation fit
on train set only.

**Model fallback chain**: `mimic3_benchmark.h5` → `gru_mimic3_pelt_f6.h5` →
`gru_mimic3_synthetic.h5` → train fresh.

**ERROR column**: `CHARTEVENTS` may or may not have an ERROR column depending
on the MIMIC-III subset. The loader detects presence and applies the filter
only when the column exists.

### `load_uci_har(model_dir)`

**Dataset**: UCI HAR 9-channel inertial signals, T=128, F=9, 6-class activity.

Downloads zip if not cached locally; detects existing zip and extracts without
re-downloading. Reads the 9 `body_acc_*` and `body_gyro_*` signals from
`/train/Inertial Signals/`.

Labels are 1-indexed in the source; shifted to 0-indexed for Keras.

**Model**: 6-class softmax output. The `predict_fn` returned from this loader
outputs `(N, 6)` softmax probabilities. The custom SHAP adapter wraps this
with `_scalar_predict_fn` that collapses to `(N,)` via `.max(axis=1)` before
passing to the Kernel-SHAP solver (which requires scalar output).

### `load_ETTh1(model_dir)`

**Dataset**: ETTh1 electricity transformer, T=96, F=7, regression target OT
(oil temperature) 24h ahead.

Target `y` is the `OT` column at `t+96` relative to the last input step.
Min-max normalisation on train split.

**Task**: `'regression'`. Metrics use MSE as the task loss.

### `load_physionet2012(data_dir, model_dir)`

**Dataset**: PhysioNet 2012 challenge ICU mortality, T=48, F=37.

Requires manual download of `set-a/` and `Outcomes-a.txt` to
`data_dir/physionet2012/`. Returns `None` if the directory is absent.

**Known issue**: training currently produces `loss=NaN` every epoch, resulting
in an untrained model. Root cause is likely un-imputed NaN features in the raw
data. See `NOTEBOOK_REVIEW.md §1.1` for fix guidance.

---

## 6. Explainer adapters (`src/explainer_adapters.py`)

### Caching

All adapters share an MD5-based pickle cache under `notebooks/cache/`. Cache
key: `hash(method | dataset_name | n_instances | sorted_hyperparams)`. Cache
hit prints `[CACHED]`; miss prints `[COMPUTED in X.Xs]`. Runtime measurement
cells use unique `dataset_name` suffixes (e.g. `mimic3_runtime_pelt`) to force
fresh computation.

### `explain_with_custom_shap`

```python
def explain_with_custom_shap(
    X, predict_fn, dataset_mean,
    dataset_name='dataset',
    n_perturbations=2048,
    segmentation='pelt',        # 'pelt' | 'uniform'
    pelt_model='l2', pelt_pen=0.5, pelt_min_size=4,
    uniform_window=6,
    feature_names=None,
) -> np.ndarray:                # (N, T, F)
```

For each instance: runs the selected segmentation strategy, then
`TimeSeriesSHAPExplainer.explain_instance(..., mode='feature')`, then
`expand_to_timesteps` to produce `(T, F)`. Stacks to `(N, T, F)`.

**Multiclass wrapper**: if `predict_fn` returns `(N, K)`, the adapter wraps it
with `_scalar_predict_fn` that applies `.max(axis=1)` before passing to the
SHAP solver. This is required because `TimeSeriesSHAPExplainer` internally
subtracts `base_value` (scalar) from `fx` (vector) — incompatible with
multi-output.

### `explain_with_timeshap`

```python
def explain_with_timeshap(
    X, predict_fn, background,
    dataset_name='dataset',
    n_samples=512,
    feature_names=None,
) -> np.ndarray:   # (N, T, F)
```

Falls back to a simplified per-timestep KernelSHAP implementation using
`shap.KernelExplainer` if the `timeshap` package is unavailable. Each
timestep is treated as one super-feature; the result is broadcast across
features (each feature of the same timestep gets the same attribution).

`background` should be a small subset of training instances `(N_bg, T, F)`.

### `explain_with_windowshap`

```python
def explain_with_windowshap(
    X, predict_fn, background,
    dataset_name='dataset',
    variant='stationary',      # 'stationary' | 'sliding' | 'dynamic'
    window_len=6,
    nsamples=512,
    feature_names=None,
) -> np.ndarray:   # (N, T, F)
```

Wraps `StatShap`, `SlidingDeepShap`, or `DynamicShap` from the external
WindowSHAP repo. All three variants use marginal SHAP (background integration),
so `N_WS_BG` background instances are required.

The WindowSHAP `wraper_predict` function contains a Python triple-loop over
`(background_instances, timesteps, features)` that is the primary source of
WindowSHAP's ~200× slower runtime compared to the custom explainer.

### `explain_with_tshap`

```python
def explain_with_tshap(
    X, predict_fn, background,
    dataset_name='dataset',
    window_len=6,
    feature_names=None,
) -> np.ndarray:   # (N, T, F)
```

Per-channel sliding-window KernelSHAP, stacked to multivariate. Each feature
channel is explained independently using `shap.KernelExplainer` with
`window_len`-sized windows as super-features. Results are stacked along the
feature axis.

---

## 7. Benchmark notebook (`notebooks/full_method_comparison.ipynb`)

### Configuration (§1)

```python
N_EVAL    = 100   # instances per dataset for explanation
N_SAMPLES = 512   # perturbation budget, shared by ALL methods
N_WS_BG   = 10    # background instances for WindowSHAP / TimeSHAP
WS_WINDOW = 6     # window length for WindowSHAP & TSHAP
```

All methods receive exactly `N_SAMPLES=512` so comparisons are compute-fair.

### Datasets (§2)

Four loaders are called; `DATASETS` list is filtered to non-None results:

| Name | T | F | Task | Classes |
|---|---|---|---|---|
| `mimic3_synthetic` | 48 | 6 | binary classification | 2 |
| `uci_har` | 128 | 9 | multiclass | 6 |
| `ETTh1` | 96 | 7 | regression | — |
| `physionet2012` | 48 | 37 | binary classification | 2 |

### Sampling (§3)

`stratified_sample(X, y, n=100, task)`: stratified by class for classification
(equal `per_class = n // n_classes` samples per class; gap filled randomly),
or random for regression.

### Method runner (§4)

Nested loop: `for ds in DATASETS` → `for method in METHODS`. Each method is
wrapped in `try/except`; failures store `None` in `PHI_RESULTS[name][method]`
and print the error message. Results stored as `(N, T, F)` arrays in memory.

Seven methods:

| Abbreviation | Adapter |
|---|---|
| `Custom-PELT` | `explain_with_custom_shap(..., segmentation='pelt')` |
| `Custom-Uniform` | `explain_with_custom_shap(..., segmentation='uniform')` |
| `TimeSHAP` | `explain_with_timeshap` |
| `WS-Stationary` | `explain_with_windowshap(..., variant='stationary')` |
| `WS-Sliding` | `explain_with_windowshap(..., variant='sliding')` |
| `WS-Dynamic` | `explain_with_windowshap(..., variant='dynamic')` |
| `TSHAP` | `explain_with_tshap` |

### Metrics (§5)

`TOP_P_VALUES = [0.70, 0.80, 0.90, 0.95]` — four percentile thresholds.

Per method × dataset, the notebook computes:

- `perturbation_ratio` at each threshold → `pert_ratio_p70 … p95` + `pert_ratio_mean`
- `sequence_ratio` at each threshold → `seq_ratio_p70 … p95` + `seq_ratio_mean`
- `deletion_auc` (scalar only)
- `faithfulness_cosine` (all NaN: no dataset has `ground_truth_importance`)
- `runtime_per_instance_s` (via fresh adapter calls with unique cache keys)

All records saved to `notebooks/cache/results.parquet`.

### Visualizations (§6)

Six figures saved to `notebooks/figures/`:

| File | Content |
|---|---|
| `perturbation_ratio.png` | 2×2 grid: ratio vs. threshold per dataset |
| `sequence_ratio.png` | 2×2 grid: ratio vs. threshold per dataset |
| `deletion_auc.png` | Grouped bar: AUC per method × dataset |
| `runtime.png` | Grouped bar (log scale): runtime per method × dataset |
| `summary_heatmap.png` | Mean rank heatmap across all metrics and datasets |
| `deletion_curves.png` | 2×2 grid: deletion degradation curves |

Summary heatmap ranking: lower rank = better. `runtime_per_instance_s` is
the only metric ranked ascending (lower runtime = better); all others ranked
descending.

### Ranked tables (§7)

Per-dataset styled DataFrame with composite `Mean Rank` column. Sorted by
mean rank (best method on top). `LOWER_IS_BETTER` set must be defined before
§7 runs (currently set in §6 — see `NOTEBOOK_REVIEW.md §1.3`).

---

## 8. Design decisions and their trade-offs

### Fixed-reference vs marginal baseline

Custom Kernel-SHAP uses the dataset-mean time series as a single fixed
baseline. This requires one model call per coalition (batch of all coalitions
= one Keras forward pass per instance). WindowSHAP marginalises over 10
background instances → 10× more model calls per coalition, plus the Python
triple-loop overhead.

Fixed-reference changes the semantic: `φ_j` measures "how much does including
feature j change the prediction relative to the mean patient" rather than "how
much does feature j change the expected prediction marginally". For ICU time
series with strong temporal correlations, the marginal approach actively
produces unrealistic inputs (mixing timesteps from different patients), so the
fixed-reference is the more defensible choice despite being a simplification.

### Multiclass wrapping via `.max(axis=1)`

The WLS Kernel-SHAP solver internally subtracts `base_value` (scalar) from
the batch predictions. For multiclass `predict_fn` returning `(N, K)`, the
adapter collapses to `(N,)` using `.max(axis=1)` (the maximum class
probability). This means the SHAP values attribute "what drives the model to
assign its highest class probability" rather than "what drives class k".
For the UCI HAR 6-class benchmark this is a simplification worth noting.

### `expand_to_timesteps` amortisation

The divide-by-window-length amortisation from Nayebi et al. Eq. 5 means that
a long segment with the same φ contributes less per timestep than a short
segment with equal φ. PELT tends to produce short, sharp segments at regime
changes, giving it a systematic advantage on per-timestep metrics. A fair
comparison should also evaluate at segment-level (perturb whole segments)
rather than atom-level after amortisation.

---

## 9. File map (current)

| File | Responsibility |
|---|---|
| `src/ts_shap_explainer.py` | Core SHAP solver, coalition sampling, local + global explainers |
| `src/segmentation.py` | Five segmentation strategies + `boundaries_from_changepoints` |
| `src/visualization.py` | Matplotlib helpers for all explanation dataclasses |
| `src/metrics.py` | Perturbation ratio, sequence ratio, deletion AUC, faithfulness cosine, runtime |
| `src/datasets.py` | Four dataset loaders + shared GRU factory + model lifecycle |
| `src/explainer_adapters.py` | Adapter wrappers for 7 methods with MD5 pickle caching |
| `src/__init__.py` | Public re-exports of all the above |
| `notebooks/full_method_comparison.ipynb` | Main 7-method × 4-dataset benchmark |
| `notebooks/pelt_vs_windowshap_comparison.ipynb` | Earlier 2-method study on MIMIC-III only |
| `D:/.../WindowSHAP/windowshap.py` | External WindowSHAP baseline (local repo) |
