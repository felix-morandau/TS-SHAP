# IMPLEMENTATION.md

End-to-end walkthrough of the CustomExplainer pipeline as exercised by
`notebooks/pelt_vs_windowshap_comparison.ipynb`. Written for the engineer who
built it: no definitions of SHAP/WLS/Kernel SHAP, no hand-holding, every
non-obvious decision explained at the call-site level.

---

## 0. Pipeline at a glance

```
X_test[i]  (48, 6)
    │
    ▼  PELTSegmentation.segment()
[(0,8), (8,21), (21,35), (35,48)]            ── per-instance boundaries, variable M_i
    │
    ▼  TimeSeriesSHAPExplainer.explain_instance(..., mode='feature')
FeatureExplanation.shap_values  (M_i, F)     ── one Shapley value per (window, feature) atom
    │
    ▼  expand_shap(phi, boundaries, T, F)    ── notebook helper
phi_ts  (T, F) = (48, 6)                     ── projected to a fixed timestep grid
    │
    ▼  loop over 60 patients → stack
pelt_glob_phi_ts  (60, 48, 6)                ── BATCH of 60 local explanations, NOT a global vector
    │
    ├──▶ np.mean(np.abs(...), axis=(0,1))    ── only used for the bar chart
    │       result: (6,)
    │
    └──▶ perturbation_ratio / sequence_ratio
              ↑
              for each patient n, use phi_ts[n] to pick which atoms to perturb in X[n]
```

The two crucial design facts to internalize:

1. **`pelt_glob_phi_ts` is a stack of 60 local explanations, not a global
   aggregate.** The metrics work per-instance against per-instance values.
   Only the bar chart collapses everything into a `(F,)` vector.
2. **`expand_shap` is the bridge** that lets variable-`M_i` PELT outputs share
   a single coordinate system `(T, F)`. Without it the per-patient outputs
   cannot be stacked.

---

## 1. Segmentation (`src/segmentation.py`)

`PELTSegmentation('l2', pen=0.5, min_size=4)` is the only strategy used in
the comparison notebook. Trace through `segment(ts)` at
`segmentation.py:360`:

1. Coerce `ts` to a `(T, F)` float array. **Important: PELT keeps it
   multivariate** — unlike `SlopeChangeSegmentation` and
   `RollingStdSegmentation`, it does **not** reduce to a univariate mean.
2. `rpt.Pelt(model='l2', min_size=4, jump=1).fit(arr)`.
3. With `model='l2'`, ruptures models each segment as **piecewise-constant in
   mean across all features jointly**. Segment cost is:
   ```
   cost(s, e) = Σ_t∈[s,e), Σ_f  (arr[t,f] − mean(arr[s:e, f]))²
   ```
   PELT minimises `total_cost + pen × n_breakpoints` exactly in O(T) average
   time via pruning. A new breakpoint is worth its `pen=0.5` cost only if it
   reduces residual sum of squares by more than 0.5.
4. `algo.predict(pen=0.5)` returns end-exclusive breakpoints **always ending
   in T**, e.g. `[8, 21, 35, 48]`.
5. Strip the trailing `T` → `[8, 21, 35]`, hand to
   `boundaries_from_changepoints` → `[(0,8), (8,21), (21,35), (35,48)]`.

Resulting segment-count distribution on the test set (from the notebook):
mean 6.34, min 1, max 10. Two patients collapse to a single segment when no
breakpoint passes the penalty test.

**Why `model='l2'` and `pen=0.5`?** L2 cost is fast (linear in T per
segment evaluation) and stable; RBF is more expressive but harder to tune.
`pen=0.5` was selected empirically to land mean segment count near 6 and
prevent collapse to M=1.

---

## 2. Local explanation (`src/ts_shap_explainer.py`)

### 2.1 `explain_instance(ts, bounds, mode='feature')`

Routes to `_explain_feature_mode` at `ts_shap_explainer.py:551`.

```python
T, F = instance.shape          # 48, 6
M    = len(boundaries)         # e.g. 4
n_atoms = M * F                # 24 atomic features
```

### 2.2 Base value

```python
full_baseline = _apply_feature_coalition(
    instance, boundaries, np.zeros(n_atoms, dtype=bool), dataset_mean
)
base_value = predict_fn(full_baseline[None])[0]
```

With every coalition bit set to 0, `_apply_feature_coalition`
(`ts_shap_explainer.py:608`) replaces every atom with
`dataset_mean[start:end, f]`. The result is exactly the dataset-mean time
series, identical for every instance. **`base_value` is therefore the
model's prediction on the average patient — not the population mean of
predictions.** This is the single most important distinction between
fixed-reference SHAP and marginal SHAP (see §5).

### 2.3 Coalition sampling — basis-first scheme

`_sample_coalitions(n_atoms=24, n_perturbations=512)` at line 643. Returns
`(514, 24)` after prepending all-off / all-on anchors. Crucially, it is
**not** pure stratified sampling:

1. **Phase 1 — basis**: include all M coalitions with exactly one active
   atom (`np.eye(M)`) and all M coalitions with exactly one inactive atom
   (`~np.eye(M)`). That's `2M = 48` rows in the budget guaranteed.
2. **Phase 2 — supplementary**: fill the remainder (`512 − 48 = 464`) with
   stratified samples from inner sizes `2 … M-2`, weighted by the Kernel
   SHAP weight class probability.

Why basis-first? After log-space normalisation the effective Kernel SHAP
weight is non-zero only for `|z|=1` and `|z|=M-1`. Pure stratified sampling
with M=68 (a typical feature-mode count) and n=512 expects ~0.8 samples per
feature at `|z|=1`, leaving ~45% of features with **zero direct
measurements**. The WLS regression then collapses to the minimum-norm
efficiency-satisfying solution `φ_j = Δ/M` — perfectly flat SHAP values.
Basis-first guarantees every atom appears in at least one informative
coalition.

This was the silent killer of the original window-mode implementation
before the basis-first fix; symptom was always uniformly flat φ.

### 2.4 Batched perturbation and forward pass

```python
perturbed = np.stack([
    _apply_feature_coalition(instance, boundaries, c, dataset_mean)
    for c in coalitions
], axis=0)                     # (514, 48, 6)

fx = predict_fn(perturbed)     # ONE Keras call on a batch of 514
```

This single batched call is the entire reason CustomExplainer is fast
compared to WindowSHAP. See §4.

### 2.5 Kernel SHAP weights

```python
sizes   = coalitions.sum(axis=1)         # (514,)
weights = _kernel_shap_weights(M=24, sizes)
```

`_kernel_shap_weights` computes
`w(z) = (M−1) / (C(M,|z|) × |z| × (M−|z|))` in log space and normalises
the regular weights by subtracting the max log-weight before
exponentiation (avoids float64 underflow for large M). Boundary rows
(`|z|=0` or `|z|=M`) get `weight = 1e6` to anchor efficiency.

### 2.6 WLS solve

```python
y  = fx − base_value                       # (514,)
Zw = Z * weights[:, None]                  # row-scaled
A  = Zw.T @ Z + 1e-6 * np.eye(M*F)         # ridge-regularised normal eq
b  = Zw.T @ y
phi = np.linalg.solve(A, b)                # (M*F,)
```

Falls back to `lstsq` on singular A. `λ=1e-6` is tiny enough not to bias
the solution against the `1e6` boundary anchor weight. Reshape
`(M*F,) → (M, F)` and return inside `FeatureExplanation`.

---

## 3. The notebook's global loop

`explain_global` in `ts_shap_explainer.py:372` is **never called** by the
PELT-vs-WindowSHAP notebook. It cannot be — `explain_global` requires a
single shared `segment_boundaries` argument for every instance, but PELT
gives different boundaries per patient. So the notebook hand-rolls the
loop in cell `a2b3c4d5`:

```python
pelt_glob_phi_ts = np.zeros((N_GLOB, T, F))      # (60, 48, 6) pre-alloc

for k, i in enumerate(glob_idx):                  # 60 random test patients
    ts     = X_test[i]
    bounds = pelt_seg.segment(ts)                 # variable M_i
    exp    = custom_explainer.explain_instance(ts, bounds, mode='feature')
    pelt_glob_phi_ts[k] = expand_shap(exp.shap_values, bounds, T, F)
```

### 3.1 What `expand_shap` does

Defined in the notebook cell `o1p2q3r4`:

```python
def expand_shap(phi_wf, boundaries, T, F):
    out = np.zeros((T, F))
    for w, (s, e) in enumerate(boundaries):
        out[s:e] = phi_wf[w] / (e - s)
    return out
```

For each segment, write `φ_w / (e-s)` into every timestep of that segment.
This is the **Nayebi et al. Eq. 5 amortisation**. Two consequences:

- A long segment with the same φ contributes **less per timestep** than a
  short segment. The metric will rank short, sharp PELT segments above
  long stable ones at equal segment-level importance.
- All patients now live in `(48, 6)`, so they can be stacked into
  `(60, 48, 6)`.

### 3.2 The "global mean" is a side-product, not the data the metrics see

```python
pelt_global_mean = np.mean(np.abs(pelt_glob_phi_ts), axis=(0, 1))   # (6,)
```

Collapses patients × timesteps into a single per-feature scalar. This is
**only consumed by the bar chart in cell `c2d3e4f5`**. The perturbation
and sequence metrics never touch `pelt_global_mean`.

---

## 4. WindowSHAP versus CustomExplainer — why the 200× gap

### 4.1 Model evaluations per coalition

| Step | CustomExplainer | WindowSHAP (`shap.KernelExplainer`) |
|---|---|---|
| For each coalition `z` | Replace inactive atoms with `dataset_mean[s:e, f]`. **1** forward pass. | Generate 50 chimeric inputs (replace inactive features with each background row in turn). **50** forward passes, averaged. |
| Theoretical interpretation | Single-reference SHAP relative to the mean patient | Marginal SHAP, estimating `E[f(X) ∣ X_z = x_z]` over the background distribution |
| When this is the right call | Strong temporal correlation in inputs; the mean is a coherent series | Tabular, approximately independent features |

For ICU time series the marginal approach actively backfires — mixing
windows across patients produces sequences a GRU has never seen, so each
of the 50 evaluations is unreliable and so is their mean. The 50× cost
buys nothing here.

### 4.2 nsamples default

| | CustomExplainer | WindowSHAP |
|---|---|---|
| Total feature count | `M × F = e.g. 4 × 6 = 24` (variable per patient) | `n_window × F = 4 × 6 = 24` (fixed) |
| Sample budget | `n_perturbations = 512` (+2 anchors) | `nsamples='auto' = 2M + 2048 = 2096` |

≈ 4× more coalitions per instance for WindowSHAP.

### 4.3 Batching

CustomExplainer stacks all 514 perturbations into **one** `predict_fn`
call. WindowSHAP, via `shap.KernelExplainer`, calls the wrapper for each
coalition with a 50-row batch (one row per background sample) — typically
2096 distinct Keras calls per test instance.

### 4.4 The Python triple-loop in `wraper_predict`

For each `wraper_predict(x)` call with `x` of shape `(50, 24)`:

```python
for i in range(50):
    for t in range(48):
        for j in range(6):
            wind_t = np.ceil((t+1)/self.window_len).astype('int') - 1
            ind = ts_x[i, wind_t, j]
            ts_x_[i, t, j] = self.all_ts[ind, t, j]
```

= 14,400 Python iterations per call, purely for index decoding before any
TF kernel runs. Multiplied across `60 × 2096 = 125,760` calls:
**~1.8 billion Python iterations**.

### 4.5 Compounded budget

| | CustomExplainer | WindowSHAP | Ratio |
|---|---|---|---|
| Model inputs per instance | 514 | `2096 × 50 = 104,800` | 204× |
| Model inputs for 60 instances | 30,840 | **6,288,000** | 204× |
| Distinct Keras calls | 60 (one per instance) | 125,760 (one per coalition) | 2096× |
| Python overhead iterations | ~750K | ~1.8 billion | 2400× |

The 200×+ gap in compute lines up with the observed 6-hour vs minutes
runtime delta. Most of the wall time goes into the Python loop, not the
GPU.

---

## 5. The evaluation metrics

Defined in notebook cell `e2f3g4h5`, called in `f2g3h4i5` and swept in
`a9d201c2`.

### 5.1 Where the weights come from

`phi_tf_batch` is **`pelt_glob_phi_ts`** for the PELT path, **`ws_glob_phi`**
for WindowSHAP. Both shapes `(60, 48, 6)`. **Both are per-instance**
arrays — the metric loop indexes `phi_tf_batch[n]` to get the SHAP values
of patient `n`, then perturbs that patient's own series `X[n]`. There is
no global aggregation step inside the metric.

For the PELT path the values inside `phi_tf_batch[n]` originate from:
- `custom_explainer.explain_instance(X_test[i], bounds, mode='feature')`
  → `FeatureExplanation.shap_values` of shape `(M_i, F)`
- → `expand_shap(..., T, F)` to `(48, 6)`

For the WindowSHAP path they originate from `ws_g.shap_values(num_output=1)`
which returns `(num_test, T, F)` directly — but internally already
amortises window-level φ over timesteps by dividing by `window_len`
(`windowshap.py:121`).

### 5.2 `perturbation_ratio` — atom-level

After the percentile fix:

```python
for n in range(len(X)):
    importance = np.abs(phi_tf_batch[n])              # (48, 6)
    flat_imp   = importance.flatten()                 # (288,)
    threshold  = np.percentile(flat_imp, top_p * 100) # scalar
    top_atoms  = np.where(flat_imp > threshold)[0]    # indices into (288,)
    for atom in top_atoms:
        t, f = divmod(atom, F)                        # F=6
        X_pert[n, t, f] = X[n, :, f].max() - X[n, t, f]   # complement flip
```

Key choices:
- `top_p` is now a **percentile threshold**, not a count. At `top_p=0.9`
  only atoms strictly above the 90th percentile get touched — i.e. the
  top ~10%. (Original buggy version perturbed `int(top_p * 288)` atoms,
  so `top_p=0.9` flipped 259 out of 288.)
- Perturbation rule: `new = X[n, :, f].max() − X[n, t, f]`. This is a
  per-patient, per-feature **complement flip relative to that patient's
  feature maximum**. For data in `[0, 1]` it pushes values to the
  opposite end of the observed range. Aggressive perturbation, designed
  to maximise the prediction-change signal.
- `divmod(atom, F)` unpacks the 288-flat index into `(t, f)` because the
  array was flattened with default row-major order; row index `t` =
  `atom // F`, column index `f` = `atom % F`.

Returns `BCE(y, predict(X_pert)) / BCE(y, predict(X_orig)) × 100`.
Higher = the explainer correctly identified atoms whose perturbation
hurts the model most.

### 5.3 `sequence_ratio` — timestep-level

```python
for n in range(len(X)):
    ts_imp    = np.abs(phi_tf_batch[n]).sum(axis=1)   # (48,) summed over F
    threshold = np.percentile(ts_imp, top_p * 100)
    top_ts    = np.where(ts_imp > threshold)[0]
    for t in top_ts:
        X_seq[n, t, :] = X[n, :, :].mean(axis=0)      # temporal mean across T
```

The unit of perturbation here is an **entire timestep** (all 6 features
at once), with **temporal mean** as replacement value (the patient's own
average across the recording, *not* the dataset mean).

This is a gentler perturbation — the GRU's hidden state can recover
quickly from a single averaged timestep — which is why both methods
cluster near 100% on this metric while showing huge separation on
`perturbation_ratio`.

### 5.4 Percentile sweep (cell `a9d201c2`)

```python
percentiles = np.arange(0.60, 0.96, 0.05)   # → top 40%, 35%, ..., 5%
```

Both metrics evaluated at all 8 thresholds; the table prints `p%` and
`top%` side by side so the inversion is always visible.

---

## 6. Code-quality observations (no correctness issues)

These are surface-level cleanups, not bugs.

1. **`expand_shap` lives in the notebook, not in the library.**
   It's a core operation shared by both metrics; it belongs alongside
   `_kernel_shap_weights` in `ts_shap_explainer.py`, probably as a public
   helper `expand_to_timesteps(phi_wf, boundaries, T) -> (T, F)`.

2. **The notebook re-implements the global loop.**
   A new helper, say
   `explain_global_variable_boundaries(dataset, segmenter, mode)`, would
   collapse the entire `a2b3c4d5` cell into one call and let other
   notebooks reuse it. Today every notebook that wants per-instance PELT
   boundaries copy-pastes the same five lines.

3. **`src/__init__.py` is out of sync with `segmentation.py`.**
   It exports `UniformSegmentation`, `ChangepointSegmentation`,
   `SlopeChangeSegmentation` but not `PELTSegmentation` or
   `RollingStdSegmentation`. The notebook works around this by doing
   `sys.path.insert(0, 'src')` and `from segmentation import ...` —
   bypassing the package altogether. Either fix `__init__.py` or remove
   `__init__.py` entirely and embrace the flat-imports style.

4. **`_apply_feature_coalition` has a Python double-loop.**
   `M × F` inner iterations per coalition × 514 coalitions = ~12K
   iterations per instance for typical M=4. Negligible against TF time
   so currently invisible — but if M grows (e.g. switching to per-patient
   per-feature segmentation) this would dominate. Vectorisable:
   precompute slice indices once, broadcast the coalition mask, do a
   single `np.where`.

5. **`base_value` is recomputed inside every `explain_instance` call**
   even though for fixed boundaries it depends only on `dataset_mean`
   (which never changes within one explainer instance). For PELT this
   is unavoidable (boundaries vary), but for `UniformSegmentation` runs
   it costs one redundant forward pass per instance. Cache it keyed on
   the boundaries tuple.

6. **No persistence of explanations.**
   The notebook recomputes PELT-CustomSHAP for 60 patients on every
   kernel restart. For the percentile sweep that's harmless; for a thesis
   that will be re-run dozens of times, save `pelt_glob_phi_ts` to disk
   alongside the data cache.

7. **The visualisation module imports `WindowExplanation` from
   `.ts_shap_explainer`** (relative) but the package never exports
   `_LocalExp`, `_mean_instance`, etc. — internal helpers leak via the
   `from .ts_shap_explainer import *` style import in `__init__.py`
   (which doesn't actually do that, but the structure suggests it was
   intended). Decide on public API and lock it down.

8. **The `_GRUWrapper` class is defined inside the notebook every run.**
   Hoist it (or a generic `KerasModelWrapper`) into `src/` so it can be
   reused.

9. **`tqdm` progress bars from WindowSHAP show through to stdout.**
   The 6-hour runs offer no useful interim signal because the progress
   bar advances once per `wraper_predict` call but each call is fast —
   the bar saturates near 100% within the first patient. A real progress
   indicator at the patient level would be more useful.

10. **The notebook uses `importlib.reload`** at the top to pick up source
    changes mid-session. This works but suggests the dev cycle is
    "edit in src/, re-run cells". Consider Jupyter's `%autoreload 2` for
    a cleaner workflow.

---

## 7. Methodological issues and gaps

Things that affect the validity of conclusions, ordered by impact.

### 7.1 N=60 is too small for a thesis-grade claim

The bar `307 % vs 222 %` is computed on the same 60 random test
patients. No confidence interval, no bootstrap. The thesis should at
least:

- Report the metric mean ± std across multiple random seeds for
  `glob_idx`.
- Run a paired Wilcoxon signed-rank test on per-patient BCE ratios.
- Ideally scale to N=300 or more — the test set has 2664 patients
  available, the bottleneck is WindowSHAP wall-time, not data.

Mitigation: rerun WindowSHAP **once** at N=300 and cache; then
CustomExplainer can be rerun cheaply for sensitivity studies.

### 7.2 Unequal background-set sizes

CustomExplainer uses 200 background patients for the dataset-mean.
WindowSHAP uses 50. With marginal SHAP, more backgrounds = less
variance. The comparison is fair only because PELT's mean is
deterministic given the background, but the asymmetry is worth
declaring.

### 7.3 The `expand_shap` divide-by-window-length is not neutral

A 20-hour PELT segment with φ=0.4 amortises to 0.02/hr. A 4-hour PELT
segment with the same φ=0.4 amortises to 0.10/hr. The percentile
threshold then picks the short segment's timesteps first.

This **systematically advantages methods that produce short, sharp
segments** in the per-timestep metric. PELT often does this near
regime changes. Whether this is "PELT correctly finding the important
moments" or "PELT cheating the metric" depends on perspective.

A neutral alternative: compare at segment-level using a metric that
doesn't require timestep amortisation (perturb whole segments instead
of top-k% atoms).

### 7.4 The complement-flip perturbation has its own bias

`X[n, :, f].max() − X[n, t, f]` is invariant to scaling but creates
unrealistic combinations when applied to multiple atoms simultaneously.
Flipping HR=0.9 → 0.1 while leaving SpO2=0.9 unchanged is physiologically
implausible. The model's prediction on such a frankenstein input is not
well-calibrated, so a large BCE change might reflect input-space
weirdness rather than genuine attribution quality.

Alternative perturbations to ablate against:
- Replace with `dataset_mean[t, f]` (same baseline as the explainer).
- Replace with a random sample from the background at the same `(t, f)`.
- Replace with Gaussian noise centred on `X[n, t, f]`.

### 7.5 Sequence-ratio replacement target is inconsistent with explainer baseline

`sequence_ratio` replaces timesteps with `X[n, :, :].mean(axis=0)` —
the **patient's own** temporal mean. CustomExplainer's baseline is the
**dataset** mean. The metric is therefore measuring sensitivity to a
different reference than the one the explainer used. This may explain
why sequence_ratio is uninformative (~100% for both methods): the
replacement is too close to what the model has effectively already seen
from that patient.

Switching to `dataset_mean[t, :]` would make the metric internally
consistent with the explainer.

### 7.6 The base_value semantics differ between the two methods

- CustomExplainer base value: `f(dataset_mean)` — model output on the
  average patient.
- WindowSHAP base value: `E_b[f(background[b])]` — average model output
  across 50 background patients.

These two numbers differ for any non-linear model. Comparing absolute φ
ranges between the two methods is therefore not meaningful; only
**rankings of atoms within a method** are.

### 7.7 The "PELT segments are clinically meaningful" claim is unverified

Section 8 of the notebook plots PELT boundaries against rolling
prediction — visually suggestive but no quantitative test. Suggested
follow-up: compute the prediction-change at each PELT boundary vs at
random timesteps of equal count. If PELT boundaries align with larger
prediction-changes than random timesteps, the claim is supported.

### 7.8 Reproducibility is fragile

`rng = np.random.default_rng(42)` is created once and then consumed in
order by `bg_idx`, `ws_bg_idx`, `glob_idx`, `ws_glob_bg_idx`. Running
any cell out of order or twice changes downstream samples. Use named
RNG streams (`rng.spawn(4)`) or seed every consumer independently.

---

## 8. Suggested next experiments

Ordered roughly by ROI for the thesis.

1. **Scale-up + statistical significance.**
   Re-run at N=300 with bootstrap CIs on both metrics. Reports
   `mean ± 95% CI` per percentile threshold. Use a paired test
   (Wilcoxon) over per-patient BCE ratios to assert "PELT > WindowSHAP".

2. **Ablate the perturbation rule.**
   Re-run the percentile sweep with three perturbations:
   complement-flip (current), dataset-mean replacement, background-sample
   replacement. If PELT's advantage holds across all three, it's robust.
   If it only holds for complement-flip, the metric is biased.

3. **Segment-level vs timestep-level metric.**
   Implement a "perturb top-k segments" version of `perturbation_ratio`
   that doesn't go through `expand_shap`. Compares apples to apples for
   methods with native segment outputs.

4. **PELT penalty sensitivity.**
   Sweep `pen ∈ {0.1, 0.3, 0.5, 1.0, 2.0, 5.0}` and plot the metric
   curves. If quality is flat across penalties, PELT is robust; if it
   peaks at a specific value, document the recipe.

5. **Compare against more baselines.**
   At minimum: `UniformSegmentation(window_size=12)` with the same
   CustomExplainer (isolates "PELT vs uniform" from "CustomExplainer vs
   WindowSHAP"). Also `DynamicWindowSHAP` from the WindowSHAP repo —
   that's the adaptive variant which is the actual fair comparison.

6. **Faithfulness on synthetic data.**
   Generate a synthetic dataset where you know exactly which (window,
   feature) atoms drive the label (e.g. a logistic regression on a
   single chosen atom). Measure how well each explainer recovers the
   ground truth. This is the only experiment that gives a real
   "correctness" verdict — the BCE-ratio metrics measure sensitivity,
   not faithfulness.

7. **Stability across runs.**
   Run CustomExplainer on the same instance 10× with different
   `random_state`. Report std of φ per atom. PELT's segmentation is
   deterministic but the coalition sampling is stochastic. Worth
   knowing the inherent variance before reading too much into a single
   run.

8. **Compute-budget parity.**
   Currently CustomExplainer uses 512 coalitions, WindowSHAP uses 2096.
   Re-run CustomExplainer at 2096 and WindowSHAP at 512 (via the
   `nsamples` argument). Does the gap close, hold, or invert? This
   isolates whether PELT is genuinely better or just under-budgeted on
   the WindowSHAP side.

9. **Cache and version the explanations.**
   Save `pelt_glob_phi_ts` and `ws_glob_phi` to disk with the config
   that produced them (seeds, N, percentile sweep range). Future
   experiments compare cache hashes — no recomputation needed for any
   downstream metric work.

10. **Test on a second dataset.**
    Everything is currently on synthetic MIMIC-III mortality. Pick one
    other dataset with a published time-series classification benchmark
    (e.g. PhysioNet, UEA archive) and rerun the comparison. A single
    dataset is a single data point.

---

## 9. Quick reference: file map

| File | Lines | Responsibility |
|---|---|---|
| `src/ts_shap_explainer.py` | 815 | Core SHAP solver, coalition sampling, local + global explainer |
| `src/segmentation.py` | 397 | All segmentation strategies (Uniform, Changepoint, SlopeChange, RollingStd, PELT) |
| `src/visualization.py` | 529 | Matplotlib plotting helpers for the dataclass outputs |
| `src/__init__.py` | 4 | Public exports (out of sync — missing PELTSegmentation) |
| `notebooks/pelt_vs_windowshap_comparison.ipynb` | 38 cells | The comparison experiment |
| `D:/Facultate/An4/Licenta/WindowSHAP/windowshap.py` | 445 | External baseline (one ndim fix applied) |

### Key cell IDs in the comparison notebook

| Cell ID | Role |
|---|---|
| `j1k2l3m4` | PELT segmentation statistics |
| `m1n2o3p4` | Background-set setup, explainer construction |
| `a2b3c4d5` | PELT global loop — populates `pelt_glob_phi_ts` |
| `b2c3d4e5` | WindowSHAP global — populates `ws_glob_phi` |
| `e2f3g4h5` | Metric function definitions |
| `f2g3h4i5` | Single-threshold metric run |
| `a9d201c2` | Percentile sweep + plots |

---

## 10. One-paragraph summary for future-you

The library computes Kernel SHAP with a **single fixed dataset-mean
baseline** rather than marginalising over a background distribution.
This is one model call per coalition (vs WindowSHAP's 50), enabling
batched evaluation and a ~200× speed-up. The `pelt_glob_phi_ts` array
is **not** a global aggregate — it's 60 stacked local explanations
projected into a common `(T, F)` grid via the notebook-side `expand_shap`
helper, because PELT produces different segment counts per patient. The
perturbation and sequence ratio metrics consume those per-patient values
directly; the only global aggregation in the entire pipeline is the
`(F,)` bar chart, which is decorative. The 307 % vs 222 % gap is real but
N=60 with no significance test, the percentile sweep validates
stability but not magnitude, and there's a credible argument that the
metric itself is biased toward methods with short segments. Fix the
sample size, add bootstrap CIs, ablate the perturbation rule, then the
result is publishable.
