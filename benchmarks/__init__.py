"""
benchmarks
==========
Dataset loaders and method adapters used by the benchmark notebooks.

This package is *not* part of the ts_shap library — it contains
experiment-specific glue code that ties the library to concrete datasets,
trained models, and baseline methods (WindowSHAP, TimeSHAP, TSHAP).

Modules
-------
loaders  – load and pre-process the four benchmark datasets
adapters – unified (N,T,F) → (N,T,F) wrappers for all seven SHAP methods
"""
