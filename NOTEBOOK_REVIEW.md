# Notebook Review: `notebooks/full_method_comparison.ipynb`

Review date: 2026-06-01  
Notebook status: do not modify (currently running or results cached)

---

## Executive Summary

The notebook is structurally sound for a benchmark study and the logic in the
core evaluation loop is correct. There are no data-corruption bugs. However,
there are six **correctness issues** that affect the validity of specific
results, three **efficiency problems** that cause avoidable recomputation, and
several **cleanness** issues that hurt reproducibility on partial re-runs.

---

## 1. Correctness Issues

### 1.1 PhysioNet model is untrained — results are meaningless

**Severity: High**

The notebook output shows PhysioNet 2012 training for 11 epochs, every one
with `loss: nan, auc: 0.5000`. The model saved to disk is a randomly-weighted
GRU that predicts a constant. All perturbation, sequence, and deletion metrics
computed on PhysioNet are therefore noise. The source is in `src/datasets.py`
`load_physionet2012`: the NaN loss almost certainly means the raw feature
arrays contain NaN or ±Inf values that were not fully caught by the
forward-fill + normal-value imputation. The PhysioNet dataset rows have highly
variable observation frequencies per patient, so some features in some
instances may be all-NaN after extraction, causing NaN propagation through the
GRU.

**Fix before reporting results**: add a `np.nan_to_num` or a stricter NaN-row
drop in `_physio_build_arrays`, retrain, verify loss < 0.65 in epoch 1.

### 1.2 `faithfulness_cosine` is all-NaN — metric serves no purpose

**Severity: Medium**

`ds.get('ground_truth_importance')` returns `None` for all four datasets,
including MIMIC-III (the "synthetic" dataset does not expose a
`ground_truth_importance` key in the dict returned by `load_synthetic_mimic`).
The column is included in `DISPLAY_COLS`, in the summary heatmap, and in the
mean-rank computation, but contains no real values. The mean-rank in Section 7
silently ignores it (pandas `.rank()` skips NaN), so the ranking is over 4
metrics, not 5, without any indication to the reader.

**Fix**: either remove `faithfulness_cosine` from `DISPLAY_COLS` since it
cannot be populated, or add `ground_truth_importance` to `load_synthetic_mimic`
(requires knowing which feature/timestep windows drive the synthetic label).

### 1.3 Cross-cell variable dependencies create fragile partial-execution state

**Severity: Medium**

Several variables are defined in one cell and consumed in later cells without
redefinition or guard:

| Variable | Defined in | Consumed in |
|---|---|---|
| `LOWER_IS_BETTER` | `cell-plot-summary-heatmap` (§6) | `cell-ranked-tables` (§7) |
| `df_ranks` | `cell-plot-summary-heatmap` (§6) | `cell-overall-rank` (§7) |
| `nrows`, `ncols` | `cell-plot-perturbation` (§6) | `cell-plot-sequence`, `cell-plot-deletion-curves` (§6) |
| `n_ds` | `cell-plot-perturbation` (§6) | `cell-plot-sequence`, `cell-plot-deletion-curves` (§6) |
| `TOP_P_VALUES` | `cell-metric-sweep-params` (§5) | `cell-plot-perturbation`, `cell-plot-sequence` (§6) |

Running any §6 or §7 cell in isolation (e.g., after a kernel restart from §6)
raises `NameError`. The `df_full` reload in `cell-plot-setup` mitigates the
data dependency but not the derived-variable dependency.

**Fix**: move `LOWER_IS_BETTER` to the global params cell (§1), and redefine
`nrows`/`ncols`/`n_ds` inside each figure cell that needs them.

### 1.4 Runtime measurement bypasses explanation cache intentionally but accumulates stale files

**Severity: Low**

`cell-runtime-measurement` calls adapters with dataset names suffixed
`_runtime_pelt`, `_runtime_uni`, etc., creating fresh cache keys. This is
correct for timing (measures real compute), but it silently doubles the cache
footprint on first run (100 instances × 7 methods × 4 datasets = 2800 extra
cached explanations in `notebooks/cache/`). Subsequent runs skip the runtime
measurements (cache hit), so measured time is 0 seconds for all methods after
the first run — not a runtime measurement at all.

**Fix**: pass `use_cache=False` to the adapters (add this parameter if it
doesn't exist), or delete the runtime cache keys before measuring, or time only
a small subset (e.g., 10 instances) to reduce the cache-pollution footprint.

### 1.5 Deletion curves recomputed for plotting after already being computed for AUC

**Severity: Low**

`cell-compute-metrics` calls `deletion_auc(...)` and stores only the scalar
AUC. `cell-plot-deletion-curves` (Figure 6) re-calls `deletion_auc(...)` on
every dataset × method pair to get the `(fracs, losses)` arrays for plotting.
This is a full double-computation of the most expensive metric in the notebook.

**Fix**: store the `(fracs, losses)` arrays alongside the AUC scalar in Section
5 (e.g., in a dict `DELETION_CURVES[name][method] = (fracs, losses)`), then
consume them in the figure cell.

### 1.6 Markdown title says six methods, table lists seven

**Severity: Low**

`section-1-header` reads *"Benchmarks six explainability methods"* but the
immediately following table shows 7 rows: Custom-PELT, Custom-Uniform,
TimeSHAP, WS-Stationary, WS-Sliding, WS-Dynamic, TSHAP.

---

## 2. Efficiency Issues

### 2.1 Deletion AUC double-computed (see §1.5)

Each call to `deletion_auc` runs `N_EVAL=100` forward passes × `DELETION_STEPS=10`
perturbation levels × 7 methods × 4 datasets = up to 28,000 predict calls.
Running it twice wastes the equivalent of one full Section 5 compute pass.

### 2.2 Runtime measurement read from cache after first run

As noted in §1.4: after the first notebook run, all runtime cells return cache
hits with elapsed ≈ 0. The runtime column in `results.parquet` reflects actual
elapsed time only from the first run. If the cache is cleared and Section 4 is
re-run, Section 5's runtime measurement would again produce real timing. This
is not obvious to a reader who hasn't cleared the cache.

### 2.3 `tab10` colormap indexed with `np.linspace`

In `cell-plot-setup`:
```python
PALETTE = plt.cm.tab10(np.linspace(0, 1, len(METHOD_ORDER)))
```
`tab10` is a discrete 10-color map. `linspace(0, 1, 7)` maps to fractional
indices `[0.0, 0.167, ..., 1.0]`, which `tab10` interpolates linearly between
its fixed 10 colors — producing blended colors not in the original palette.
For 7 methods the result is acceptable visually but inconsistent with how
`tab10` is intended to be used. Same issue in `cell-plot-deletion-auc` and
`cell-plot-runtime` with `Set2`.

**Fix**: `PALETTE = [plt.cm.tab10(i) for i in range(len(METHOD_ORDER))]`

---

## 3. Cleanness Issues

### 3.1 Section 8 is an unfilled template

The conclusions cell has placeholders:
```
*(summarise which methods consistently achieve higher ratios)*
```
This is appropriate for an in-progress benchmark but should be filled before
treating the notebook as a finished artifact.

### 3.2 `cell-plot-setup` reloads from parquet; `cell-plot-deletion-curves` uses in-memory `PHI_RESULTS`

Section 6 fetches `df_full` from disk (idempotent, good), but Figure 6 reads
from `PHI_RESULTS` which is only defined in the current kernel session. If the
notebook is resumed from §6 after a kernel restart, Figure 6 silently produces
an empty plot because `PHI_RESULTS` is not defined. No error is raised because
the inner `try/except` swallows the `NameError`.

**Fix**: save `PHI_RESULTS` to disk (as a pickle or NPZ per dataset) at the end
of Section 4.

### 3.3 `stratified_sample` truncates with `idx[:n]` — may produce fewer than `n` samples

If `len(classes) * per_class > n` and classes are unbalanced, the slice
`idx[:n]` can discard valid samples. The function returns fewer than the
requested `N_EVAL` without raising or warning. Downstream metric cells assume
`X_eval.shape[0] == N_EVAL`.

### 3.4 Error output is swallowed in the method runner

```python
except Exception as e:
    print('    FAILED: {}'.format(e))
    PHI_RESULTS[name]['Custom-PELT'] = None
```
Only the exception message is printed, not the traceback. On a first run with a
new dataset, this hides the root cause. Use `traceback.print_exc()` or at
minimum `repr(e)` to preserve type information.

### 3.5 `cell-runtime-measurement` lambda bodies duplicate adapter call signatures

The 7 lambdas in `method_fns` repeat the full keyword-argument call for each
adapter. If any adapter signature changes (e.g., adding a required parameter),
all 7 lambdas need updating. A small helper that wraps the cached call and adds
a fresh dataset_name suffix would reduce the duplication.

### 3.6 `N_WS_BG = 10` background is very small for marginal-SHAP methods

TimeSHAP and WindowSHAP integrate over the background distribution to estimate
`E[f(X)|z]`. With 10 background samples the variance of that estimate is high,
especially for UCI HAR (9 channels, 128 timesteps). This is a methodological
note rather than a code bug, but the choice should be documented in the
notebook.

---

## 4. Summary Table

| # | Issue | Severity | Affects results? |
|---|---|---|---|
| 1.1 | PhysioNet model untrained (NaN loss) | **High** | Yes — all PhysioNet metrics are noise |
| 1.2 | `faithfulness_cosine` all-NaN | **Medium** | Silently excluded from mean rank |
| 1.3 | Cross-cell variable dependencies | **Medium** | Partial-run failures |
| 1.4 | Runtime cache double-pollution | Low | Runtime column stale after first run |
| 1.5 | Deletion curves double-computed | Low | Wasted compute, not wrong |
| 1.6 | Markdown says 6 methods, has 7 | Low | Cosmetic |
| 2.1 | Deletion AUC double-computed | Efficiency | — |
| 2.2 | Runtime reads from cache after first run | Efficiency | — |
| 2.3 | Discrete colormap fractional indexing | Efficiency / cosmetic | — |
| 3.1 | Section 8 placeholder conclusions | Cleanness | — |
| 3.2 | `PHI_RESULTS` not persisted; Figure 6 breaks on restart | Cleanness | Plotting |
| 3.3 | `stratified_sample` can return < N | Cleanness | Edge case |
| 3.4 | Exception tracebacks swallowed | Cleanness | Debugging |
| 3.5 | Lambda duplication in runtime cell | Cleanness | Maintenance |
| 3.6 | `N_WS_BG=10` undocumented choice | Methodological | Marginal-SHAP variance |

---

## 5. Suggested Priority Fixes (before thesis submission)

1. **Fix PhysioNet NaN loss** (§1.1) — investigate and fix `load_physionet2012`
   imputation; retrain. Without this, 1 of 4 dataset columns is garbage.
2. **Remove or populate `faithfulness_cosine`** (§1.2) — either add a synthetic
   ground-truth mask to MIMIC-III or drop the column.
3. **Fix Section 8 conclusions** (§3.1) — fill in after the full benchmark
   completes.
4. **Move `LOWER_IS_BETTER` to §1 global params** (§1.3) — makes §7 runnable
   in isolation.
5. **Persist `PHI_RESULTS` to disk** (§3.2) — allows Figure 6 regeneration
   without re-running §4.
6. **Fix deletion curve double-computation** (§1.5 / §2.1) — cache
   `(fracs, losses)` in a dict and reuse in Figure 6.
