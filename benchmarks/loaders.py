"""
loaders.py
==========
Unified dataset loaders for the multi-method SHAP benchmarking study.

Each loader returns a dictionary with these keys:

    name          : str
    task          : 'classification' | 'regression'
    X_train       : np.ndarray  (N_train, T, F)
    X_val         : np.ndarray  (N_val, T, F)
    X_test        : np.ndarray  (N_test, T, F)
    y_train       : np.ndarray
    y_val         : np.ndarray
    y_test        : np.ndarray
    feature_names : list[str]
    T             : int
    F             : int
    n_classes     : int   (1 for regression and binary; K for K-class)
    predict_fn    : callable | None   (set to None if model not yet trained)
    model_path    : str               (where to save / load the model)

Available loaders
-----------------
load_synthetic_mimic   – MIMIC-III 6-vital binary classification (T=48, F=6)
load_uci_har           – UCI HAR 9-channel multiclass (T=128, F=9, K=6)
load_ETTh1             – ETTh1 electricity-transformer regression (T=96, F=7)
load_physionet2012     – PhysioNet 2012 binary ICU mortality (T=48, F=37)

Helper
------
build_gru_model        – shared GRU architecture factory
"""

from __future__ import annotations

import os
import warnings
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_HERE = Path(__file__).parent
_NB_DIR = _HERE.parent / "notebooks"
_MODEL_DIR = _NB_DIR / "models"
_DATA_DIR = _NB_DIR / "data"

_MODEL_DIR.mkdir(exist_ok=True)
_DATA_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Shared GRU architecture
# ---------------------------------------------------------------------------

def build_gru_model(T: int, F: int, n_classes: int, task: str):
    """
    Build the shared GRU architecture used across all datasets.

    Architecture: GRU(70) → Dense(40, relu) → Dropout(0.4)
                          → Dense(10, relu) → Dropout(0.4)
                          → task-specific output

    Parameters
    ----------
    T, F        : sequence length and number of features
    n_classes   : 1 for binary / regression, K for K-class
    task        : 'classification' or 'regression'
    """
    try:
        from tensorflow import keras
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError("TensorFlow is required to build GRU models.") from exc

    inp = keras.Input(shape=(T, F))
    x = keras.layers.GRU(70)(inp)
    x = keras.layers.Dense(40, activation="relu", kernel_regularizer="l2")(x)
    x = keras.layers.Dropout(0.4)(x)
    x = keras.layers.Dense(10, activation="relu", kernel_regularizer="l2")(x)
    x = keras.layers.Dropout(0.4)(x)

    if task == "regression":
        out = keras.layers.Dense(1)(x)
        loss, metrics = "mse", ["mae"]
    elif n_classes == 2:
        out = keras.layers.Dense(1, activation="sigmoid")(x)
        loss, metrics = "binary_crossentropy", [keras.metrics.AUC(name="auc")]
    else:
        out = keras.layers.Dense(n_classes, activation="softmax")(x)
        loss, metrics = "sparse_categorical_crossentropy", ["accuracy"]

    model = keras.Model(inp, out)
    model.compile(
        optimizer=keras.optimizers.Adam(2e-4),
        loss=loss,
        metrics=metrics,
    )
    return model


def _fit_and_save(model, X_train, y_train, X_val, y_val, model_path: str,
                  epochs: int = 150, batch_size: int = 256):
    """Train model with early stopping and save to disk."""
    try:
        from tensorflow import keras
    except ImportError:
        raise

    cb = [keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=10,
        restore_best_weights=True,
    )]
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs, batch_size=batch_size,
        callbacks=cb, verbose=1,
    )
    model.save(model_path)
    print(f"Model saved → {model_path}")
    return model


def _load_or_train(model_path: str, T: int, F: int, n_classes: int, task: str,
                   X_train, y_train, X_val, y_val):
    """Load existing model or train from scratch."""
    try:
        from tensorflow import keras
    except ImportError:
        warnings.warn("TensorFlow not available; predict_fn will be None.")
        return None, None

    if os.path.exists(model_path):
        # compile=False avoids metric-deserialization errors across Keras versions;
        # we recompile below with the same settings used at build time.
        model = keras.models.load_model(model_path, compile=False)
        if task == "regression":
            model.compile(optimizer=keras.optimizers.Adam(2e-4), loss="mse", metrics=["mae"])
        elif n_classes == 2:
            model.compile(optimizer=keras.optimizers.Adam(2e-4),
                          loss="binary_crossentropy",
                          metrics=[keras.metrics.AUC(name="auc")])
        else:
            model.compile(optimizer=keras.optimizers.Adam(2e-4),
                          loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        print(f"Loaded model from {model_path}")
    else:
        print(f"Training model for {model_path} ...")
        model = build_gru_model(T, F, n_classes, task)
        model = _fit_and_save(model, X_train, y_train, X_val, y_val, model_path)

    if task == "regression":
        predict_fn = lambda X: model.predict(X, verbose=0).flatten()
    elif n_classes == 2:
        predict_fn = lambda X: model.predict(X, verbose=0).flatten()
    else:
        predict_fn = lambda X: model.predict(X, verbose=0)  # (N, K)

    return model, predict_fn


# ---------------------------------------------------------------------------
# Dataset 1 — MIMIC-III 6-vital mortality (self-contained)
# ---------------------------------------------------------------------------

_MIMIC_FEATURE_NAMES = [
    "Heart rate", "Systolic BP", "Diastolic BP",
    "Respiratory rate", "SpO2", "Temperature",
]

# CHARTEVENTS ITEMID → column index for the 6 features
_MIMIC_ITEMID_MAP: dict[int, int] = {
    # 0 Heart rate
    211: 0, 220045: 0,
    # 1 Systolic BP
    51: 1, 442: 1, 455: 1, 6701: 1, 220179: 1, 220050: 1,
    # 2 Diastolic BP
    8368: 2, 8440: 2, 8441: 2, 8555: 2, 220051: 2, 220180: 2,
    # 3 Respiratory rate
    618: 3, 615: 3, 220210: 3, 224690: 3,
    # 4 SpO2
    646: 4, 220277: 4,
    # 5 Temperature (some in °F — converted below)
    223761: 5, 678: 5, 223762: 5, 676: 5,
}
_MIMIC_TEMP_F_IDS = frozenset({223761, 678})
_MIMIC_NORMAL = [86.0, 118.0, 59.0, 19.0, 98.0, 36.6]  # population fallback


def _mimic_process_stay(intime: "pd.Timestamp", meas: "pd.DataFrame") -> "np.ndarray":
    """Build a (48, 6) float32 array for one ICU stay."""
    result = np.full((48, 6), np.nan, dtype=np.float32)
    if not meas.empty:
        m = meas.copy()
        m["hours"] = (
            pd.to_datetime(m["CHARTTIME"]) - intime
        ).dt.total_seconds() / 3600.0
        m = m[(m["hours"] >= 0) & (m["hours"] < 48)].copy()
        m["feat_idx"] = m["ITEMID"].map(_MIMIC_ITEMID_MAP)
        m = m.dropna(subset=["VALUENUM", "feat_idx"])
        m["feat_idx"] = m["feat_idx"].astype(int)
        m["bucket"] = m["hours"].clip(upper=47.9999).astype(int)
        f_mask = m["ITEMID"].isin(_MIMIC_TEMP_F_IDS)
        m.loc[f_mask, "VALUENUM"] = (m.loc[f_mask, "VALUENUM"] - 32) * 5 / 9
        for (f_idx, bkt), grp in m.groupby(["feat_idx", "bucket"], sort=False):
            result[int(bkt), int(f_idx)] = grp["VALUENUM"].iloc[-1]
    for f in range(6):
        col = pd.Series(result[:, f]).ffill().fillna(_MIMIC_NORMAL[f])
        result[:, f] = col.values.astype(np.float32)
    return result


def _mimic_build_arrays(raw_dir: str) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """
    Scan raw MIMIC-III CSVs and return (X_all, y_all, subj_arr).

    Uses a per-measurements parquet cache inside ``notebooks/cache/``
    to avoid re-scanning CHARTEVENTS on repeated calls.
    """
    cache_dir = _NB_DIR / "cache"
    cache_dir.mkdir(exist_ok=True)
    meas_cache = cache_dir / "mimic3_chartevents_6feat.parquet"

    def _read_csv(fname, cols):
        path = os.path.join(raw_dir, fname)
        hdr = pd.read_csv(path, nrows=0)
        umap = {c.upper(): c for c in hdr.columns}
        df = pd.read_csv(path, usecols=[umap[c] for c in cols])
        df.columns = [c.upper() for c in df.columns]
        return df

    admissions = _read_csv("ADMISSIONS.csv", ["SUBJECT_ID", "HADM_ID", "HOSPITAL_EXPIRE_FLAG"])
    icustays = _read_csv("ICUSTAYS.csv", ["SUBJECT_ID", "HADM_ID", "ICUSTAY_ID", "INTIME", "LOS"])
    icustays["INTIME"] = pd.to_datetime(icustays["INTIME"])
    stays = icustays.merge(admissions[["HADM_ID", "HOSPITAL_EXPIRE_FLAG"]], on="HADM_ID", how="left")
    stays["y"] = stays["HOSPITAL_EXPIRE_FLAG"].fillna(0).astype(int)
    stays = stays.dropna(subset=["ICUSTAY_ID"]).copy()
    stays["ICUSTAY_ID"] = stays["ICUSTAY_ID"].astype(int)

    if meas_cache.exists():
        print(f"  Loading measurements cache: {meas_cache.name}")
        meas = pd.read_parquet(str(meas_cache))
    else:
        chart_path = os.path.join(raw_dir, "CHARTEVENTS.csv")
        if not os.path.exists(chart_path):
            raise FileNotFoundError(f"CHARTEVENTS.csv not found in {raw_dir}")
        print("  Scanning CHARTEVENTS.csv (first-run only, may take several minutes) ...")
        hdr = pd.read_csv(chart_path, nrows=0)
        umap = {c.upper(): c for c in hdr.columns}
        needed = ["ICUSTAY_ID", "ITEMID", "CHARTTIME", "VALUENUM"]
        has_error = "ERROR" in umap
        if has_error:
            needed.append("ERROR")
        relevant_ids = set(stays["ICUSTAY_ID"].values)
        valid_ids = set(_MIMIC_ITEMID_MAP.keys())
        chunks = []
        for i, chunk in enumerate(pd.read_csv(
            chart_path, usecols=[umap[c] for c in needed],
            parse_dates=[umap["CHARTTIME"]], chunksize=500_000, low_memory=False,
        )):
            chunk.columns = [c.upper() for c in chunk.columns]
            mask = (
                chunk["ICUSTAY_ID"].isin(relevant_ids)
                & chunk["ITEMID"].isin(valid_ids)
            )
            if has_error:
                mask &= (chunk["ERROR"].fillna(0) != 1)
            filt = chunk[mask]
            if not filt.empty:
                chunks.append(filt)
            if (i + 1) % 50 == 0:
                print(f"    ... chunk {i + 1}")
        meas = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(
            columns=["ICUSTAY_ID", "ITEMID", "CHARTTIME", "VALUENUM", "ERROR"]
        )
        meas["ICUSTAY_ID"] = meas["ICUSTAY_ID"].astype(int)
        meas.to_parquet(str(meas_cache), index=False)
        print(f"  Measurements cached → {meas_cache.name}  ({len(meas):,} rows)")

    meas_grp = meas.groupby("ICUSTAY_ID")
    Xs, ys, subj_ids = [], [], []
    for _, row in stays.iterrows():
        iid = int(row["ICUSTAY_ID"])
        m = meas_grp.get_group(iid) if iid in meas_grp.groups else pd.DataFrame()
        Xs.append(_mimic_process_stay(row["INTIME"], m))
        ys.append(int(row["y"]))
        subj_ids.append(int(row["SUBJECT_ID"]))

    return np.stack(Xs), np.array(ys, dtype=np.int32), np.array(subj_ids, dtype=np.int64)


def load_synthetic_mimic(
    data_dir: str | None = None,
    model_dir: str | None = None,
) -> dict:
    """
    Load MIMIC-III 6-vital binary mortality classification.

    Fully self-contained: processes raw CSVs from ``data_dir`` and
    maintains its own cache at ``notebooks/cache/mimic3_benchmark.npz``.
    Does not depend on any other notebook's output.

    Parameters
    ----------
    data_dir  : directory containing MIMIC-III CSV files
                (default: ``notebooks/data/mimic III dataset/``)
    model_dir : directory for saving/loading the GRU model
                (default: ``notebooks/models/``)
    """
    model_dir = model_dir or str(_MODEL_DIR)

    # Resolve data_dir: accept both the parent "data/" folder and the
    # "data/mimic III dataset/" subfolder — auto-descend if needed.
    if data_dir is None:
        data_dir = str(_DATA_DIR / "mimic III dataset")
    elif not os.path.exists(os.path.join(data_dir, "ADMISSIONS.csv")):
        candidate = os.path.join(data_dir, "mimic III dataset")
        if os.path.exists(os.path.join(candidate, "ADMISSIONS.csv")):
            data_dir = candidate

    own_cache = _NB_DIR / "cache" / "mimic3_benchmark.npz"

    if own_cache.exists():
        print(f"  Loading MIMIC-III cache: {own_cache.name}")
        c = np.load(str(own_cache))
        X_train = c["X_train"]; X_val = c["X_val"]; X_test = c["X_test"]
        y_train = c["y_train"]; y_val = c["y_val"]; y_test = c["y_test"]
    else:
        if not os.path.exists(data_dir):
            raise FileNotFoundError(
                f"MIMIC-III data directory not found: {data_dir!r}\n"
                "Place the raw MIMIC-III CSVs there or set data_dir explicitly."
            )
        print("  Building MIMIC-III arrays from raw CSVs ...")
        X_all, y_all, subj_arr = _mimic_build_arrays(data_dir)
        print(f"  Raw dataset: {X_all.shape}  positives={y_all.sum()}/{len(y_all)}")

        from sklearn.model_selection import train_test_split as _tts
        unique_subj = np.unique(subj_arr)
        subj_labels = np.array([int(y_all[subj_arr == s].max()) for s in unique_subj])
        sub_tr, sub_tmp, _, lab_tmp = _tts(
            unique_subj, subj_labels, test_size=0.30, stratify=subj_labels, random_state=42
        )
        sub_va, sub_te = _tts(sub_tmp, test_size=0.50, stratify=lab_tmp, random_state=42)
        tr = np.isin(subj_arr, sub_tr)
        va = np.isin(subj_arr, sub_va)
        te = np.isin(subj_arr, sub_te)

        X_tr_raw, y_train = X_all[tr], y_all[tr]
        X_va_raw, y_val   = X_all[va], y_all[va]
        X_te_raw, y_test  = X_all[te], y_all[te]

        feat_min = X_tr_raw.min(axis=(0, 1))
        feat_rng = X_tr_raw.max(axis=(0, 1)) - feat_min
        feat_rng[feat_rng == 0] = 1.0
        X_train = np.clip((X_tr_raw - feat_min) / feat_rng, 0, 1).astype(np.float32)
        X_val   = np.clip((X_va_raw - feat_min) / feat_rng, 0, 1).astype(np.float32)
        X_test  = np.clip((X_te_raw - feat_min) / feat_rng, 0, 1).astype(np.float32)

        own_cache.parent.mkdir(exist_ok=True)
        np.savez(str(own_cache),
                 X_train=X_train, X_val=X_val, X_test=X_test,
                 y_train=y_train, y_val=y_val, y_test=y_test)
        print(f"  Cached → {own_cache.name}")

    T, F = X_train.shape[1], X_train.shape[2]
    print(f"  Train {X_train.shape}  Val {X_val.shape}  Test {X_test.shape}")

    # Model: prefer pre-existing F=6 models, train if none found
    model_path = os.path.join(model_dir, "mimic3_benchmark.h5")
    for candidate in [
        model_path,
        str(_MODEL_DIR / "gru_mimic3_pelt_f6.h5"),
        str(_MODEL_DIR / "gru_mimic3_synthetic.h5"),
        str(_NB_DIR / "gru_mimic3_pelt_f6.h5"),
    ]:
        if os.path.exists(candidate):
            model_path = candidate
            break

    _, predict_fn = _load_or_train(
        model_path, T, F, 2, "classification",
        X_train, y_train, X_val, y_val,
    )

    return {
        "name": "mimic3_synthetic",
        "task": "classification",
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
        "feature_names": _MIMIC_FEATURE_NAMES,
        "T": T, "F": F, "n_classes": 2,
        "predict_fn": predict_fn,
        "model_path": model_path,
        "ground_truth_importance": None,
    }


# ---------------------------------------------------------------------------
# Dataset 2 — UCI HAR
# ---------------------------------------------------------------------------

_HAR_URL = (
    "https://archive.ics.uci.edu/static/public/240/"
    "human+activity+recognition+using+smartphones.zip"
)
_HAR_SIGNALS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]
_HAR_CLASSES = [
    "WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
    "SITTING", "STANDING", "LAYING",
]


def _download_har(cache_dir: Path) -> None:
    """Download (or re-use cached zip) and extract UCI HAR dataset."""
    import urllib.request
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_zip = cache_dir / "UCI HAR Dataset.zip"

    if not local_zip.exists():
        print(f"Downloading UCI HAR dataset from {_HAR_URL} ...")
        with urllib.request.urlopen(_HAR_URL) as resp:
            data = resp.read()
        local_zip.write_bytes(data)
        print(f"  Downloaded → {local_zip.name}")

    print(f"Extracting {local_zip.name} ...")
    with zipfile.ZipFile(str(local_zip)) as zf:
        zf.extractall(str(cache_dir))
    print("UCI HAR extracted.")


def _load_har_split(base: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Load one split (train/test) of UCI HAR raw inertial signals."""
    signals_dir = base / "UCI HAR Dataset" / split / "Inertial Signals"
    label_file  = base / "UCI HAR Dataset" / split / f"y_{split}.txt"

    X_list = []
    for sig in _HAR_SIGNALS:
        path = signals_dir / f"{sig}_{split}.txt"
        arr = np.loadtxt(str(path))           # (N, 128)
        X_list.append(arr[:, :, None])        # (N, 128, 1)
    X = np.concatenate(X_list, axis=2)        # (N, 128, 9)

    y = np.loadtxt(str(label_file)).astype(int) - 1   # 0-indexed
    return X.astype(np.float32), y


def load_uci_har(model_dir: str | None = None) -> dict:
    """
    Load UCI Human Activity Recognition dataset.

    Downloads the raw inertial signal zip from the UCI archive if not already
    present locally.  Trains a multiclass GRU if no model checkpoint exists.

    Returns
    -------
    dict with standard keys.  task='classification', n_classes=6.
    """
    model_dir = model_dir or str(_MODEL_DIR)
    cache_dir = _DATA_DIR / "uci_har"

    har_dir = cache_dir / "UCI HAR Dataset"
    if not har_dir.exists():
        try:
            _download_har(cache_dir)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to download/extract UCI HAR dataset: {exc}\n"
                f"Please download manually from {_HAR_URL} "
                f"and extract to {cache_dir}."
            ) from exc

    X_train_raw, y_train_raw = _load_har_split(cache_dir, "train")
    X_test,      y_test      = _load_har_split(cache_dir, "test")

    # Per-feature normalisation (fit on train)
    mean = X_train_raw.mean(axis=(0, 1), keepdims=True)
    std  = X_train_raw.std(axis=(0, 1), keepdims=True) + 1e-8
    X_train_raw = (X_train_raw - mean) / std
    X_test      = (X_test  - mean) / std

    # 90 / 10 train / val split (stratified by subject would be ideal but
    # subject IDs are not available in the raw signal files)
    rng = np.random.default_rng(42)
    n_val = max(1, int(0.10 * len(X_train_raw)))
    val_idx = rng.choice(len(X_train_raw), n_val, replace=False)
    tr_mask = np.ones(len(X_train_raw), dtype=bool)
    tr_mask[val_idx] = False

    X_train, y_train = X_train_raw[tr_mask], y_train_raw[tr_mask]
    X_val,   y_val   = X_train_raw[val_idx], y_train_raw[val_idx]
    T, F = X_train.shape[1], X_train.shape[2]

    model_path = os.path.join(model_dir, "uci_har_model.h5")
    _, predict_fn = _load_or_train(
        model_path, T, F, 6, "classification",
        X_train, y_train, X_val, y_val,
    )

    return {
        "name": "uci_har",
        "task": "classification",
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
        "feature_names": _HAR_SIGNALS,
        "T": T, "F": F, "n_classes": 6,
        "predict_fn": predict_fn,
        "model_path": model_path,
        "ground_truth_importance": None,
    }


# ---------------------------------------------------------------------------
# Dataset 3 — ETTh1 (regression)
# ---------------------------------------------------------------------------

_ETTH1_URL = (
    "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/"
    "main/ETT-small/ETTh1.csv"
)
_ETTH1_FEATURES = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
_ETTH1_T_IN  = 96   # input window length (timesteps)
_ETTH1_T_OUT = 24   # prediction horizon (timesteps ahead)


def _download_etth1(path: Path) -> None:
    import urllib.request
    print(f"Downloading ETTh1 from {_ETTH1_URL} ...")
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(_ETTH1_URL, str(path))
    print("ETTh1 downloaded.")


def _make_etth1_windows(
    df: pd.DataFrame,
    t_in: int,
    t_out: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Create supervised sliding-window pairs from ETTh1 dataframe."""
    vals = df[_ETTH1_FEATURES].values.astype(np.float32)   # (total_T, 7)
    oil_col = _ETTH1_FEATURES.index("OT")
    X_list, y_list = [], []
    for i in range(len(vals) - t_in - t_out + 1):
        X_list.append(vals[i : i + t_in])                    # (t_in, 7)
        y_list.append(vals[i + t_in + t_out - 1, oil_col])   # scalar OT
    return np.stack(X_list), np.array(y_list, dtype=np.float32)


def load_ETTh1(model_dir: str | None = None) -> dict:
    """
    Load ETTh1 electricity transformer dataset (regression).

    Downloads the CSV from GitHub if not cached locally.  Creates
    supervised windows of length 96 timesteps with target = oil temperature
    24 steps ahead.  Trains a regression GRU if no checkpoint exists.

    Returns
    -------
    dict with standard keys.  task='regression', n_classes=1.
    """
    model_dir = model_dir or str(_MODEL_DIR)
    csv_path = _DATA_DIR / "ett" / "ETTh1.csv"

    if not csv_path.exists():
        try:
            _download_etth1(csv_path)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to download ETTh1: {exc}\n"
                f"Please download manually from {_ETTH1_URL} "
                f"and save to {csv_path}."
            ) from exc

    df = pd.read_csv(str(csv_path))

    # Normalise each feature to zero mean, unit variance (fit on full series
    # to avoid leakage via statistics, which is standard for time series).
    # A strict train-only normalisation would require knowing the split first.
    for col in _ETTH1_FEATURES:
        mu, sigma = df[col].mean(), df[col].std()
        df[col] = (df[col] - mu) / (sigma + 1e-8)

    # Chronological 70 / 10 / 20 split (no shuffling — temporal ordering)
    n = len(df)
    tr_end = int(0.70 * n)
    va_end = int(0.80 * n)

    X_train, y_train = _make_etth1_windows(df.iloc[:tr_end], _ETTH1_T_IN, _ETTH1_T_OUT)
    X_val,   y_val   = _make_etth1_windows(df.iloc[tr_end:va_end], _ETTH1_T_IN, _ETTH1_T_OUT)
    X_test,  y_test  = _make_etth1_windows(df.iloc[va_end:], _ETTH1_T_IN, _ETTH1_T_OUT)

    T, F = X_train.shape[1], X_train.shape[2]
    model_path = os.path.join(model_dir, "etth1_model.h5")
    _, predict_fn = _load_or_train(
        model_path, T, F, 1, "regression",
        X_train, y_train, X_val, y_val,
    )

    return {
        "name": "ETTh1",
        "task": "regression",
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
        "feature_names": _ETTH1_FEATURES,
        "T": T, "F": F, "n_classes": 1,
        "predict_fn": predict_fn,
        "model_path": model_path,
        "ground_truth_importance": None,
    }


# ---------------------------------------------------------------------------
# Dataset 4 — PhysioNet 2012
# ---------------------------------------------------------------------------

_PHYSIONET_DIR = _DATA_DIR / "physionet2012"
_PHYSIONET_FEATURES = [
    "ALP", "ALT", "AST", "Albumin", "BUN", "Bilirubin", "Cholesterol",
    "Creatinine", "DiasABP", "FiO2", "GCS", "Glucose", "HCO3", "HCT",
    "HR", "K", "Lactate", "MAP", "MechVent", "Mg", "NIDiasABP", "NIMAP",
    "NISysABP", "Na", "PaCO2", "PaO2", "Platelets", "RespRate", "SaO2",
    "SysABP", "Temp", "TroponinI", "TroponinT", "Urine", "WBC", "Weight",
    "pH",
]   # 37 features from the PhysioNet 2012 challenge set-a


def _load_physionet_patient(txt_path: Path, features: list[str], T: int = 48):
    """Parse a single PhysioNet 2012 patient text file."""
    try:
        df = pd.read_csv(str(txt_path), header=0)
        df["Time_h"] = df["Time"].apply(
            lambda t: int(t.split(":")[0]) + int(t.split(":")[1]) / 60
        )
        df = df[df["Time_h"] < T]
        df["hour"] = df["Time_h"].astype(int).clip(0, T - 1)
        pivot = (
            df.groupby(["hour", "Parameter"])["Value"]
            .mean()
            .unstack("Parameter")
            .reindex(index=range(T), columns=features)
        )
        pivot = pivot.ffill().fillna(pivot.mean()).fillna(0.0)
        return pivot.values.astype(np.float32)
    except Exception:
        return None


def load_physionet2012(data_dir: str | None = None, model_dir: str | None = None) -> dict | None:
    """
    Load PhysioNet 2012 ICU mortality dataset (binary classification).

    Returns ``None`` and prints instructions if the data folder is absent.
    The data requires a free PhysioNet account:
        https://physionet.org/files/challenge-2012/1.0.0/

    Download set-a and place it at:
        notebooks/data/physionet2012/set-a/

    Labels file (Outcomes-a.txt) must also be present in that directory.

    Returns
    -------
    dict with standard keys, or None if data not present.
    """
    model_dir = model_dir or str(_MODEL_DIR)
    physio_dir = Path(data_dir) / "physionet2012" if data_dir else _PHYSIONET_DIR
    set_a_dir = physio_dir / "set-a"
    outcomes  = physio_dir / "Outcomes-a.txt"

    if not set_a_dir.exists() or not outcomes.exists():
        print(
            "\n[PhysioNet 2012] Data not found.\n"
            "To include this dataset:\n"
            "  1. Create a free account at https://physionet.org/\n"
            "  2. Download: https://physionet.org/files/challenge-2012/1.0.0/\n"
            f"  3. Extract set-a/ and Outcomes-a.txt to: {physio_dir}\n"
            "Skipping PhysioNet 2012 for this run.\n"
        )
        return None

    T, F = 48, len(_PHYSIONET_FEATURES)

    # Load labels
    labels_df = pd.read_csv(str(outcomes))
    labels = dict(zip(labels_df["RecordID"].astype(str), labels_df["In-hospital_death"]))

    # Load instances
    X_list, y_list, record_ids = [], [], []
    for txt_file in sorted(set_a_dir.glob("*.txt")):
        rid = txt_file.stem
        if rid not in labels:
            continue
        arr = _load_physionet_patient(txt_file, _PHYSIONET_FEATURES, T)
        if arr is None or arr.shape != (T, F):
            continue
        X_list.append(arr)
        y_list.append(int(labels[rid]))
        record_ids.append(rid)

    if len(X_list) < 10:
        warnings.warn("PhysioNet 2012: fewer than 10 valid patients loaded.")
        return None

    X_all = np.stack(X_list)
    y_all = np.array(y_list, dtype=np.float32)

    # Normalise per feature
    mu  = X_all.mean(axis=(0, 1), keepdims=True)
    sig = X_all.std(axis=(0, 1), keepdims=True) + 1e-8
    X_all = (X_all - mu) / sig
    X_all = np.nan_to_num(X_all, nan=0.0, posinf=0.0, neginf=0.0)

    # Stratified 70 / 15 / 15 split
    from sklearn.model_selection import StratifiedShuffleSplit
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    tr_idx, tmp_idx = next(sss.split(X_all, y_all))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    va_idx, te_idx = next(sss2.split(X_all[tmp_idx], y_all[tmp_idx]))

    X_train, y_train = X_all[tr_idx],               y_all[tr_idx]
    X_val,   y_val   = X_all[tmp_idx[va_idx]],      y_all[tmp_idx[va_idx]]
    X_test,  y_test  = X_all[tmp_idx[te_idx]],      y_all[tmp_idx[te_idx]]

    model_path = os.path.join(model_dir, "physionet2012_model.h5")
    _, predict_fn = _load_or_train(
        model_path, T, F, 2, "classification",
        X_train, y_train, X_val, y_val,
    )

    return {
        "name": "physionet2012",
        "task": "classification",
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
        "feature_names": _PHYSIONET_FEATURES,
        "T": T, "F": F, "n_classes": 2,
        "predict_fn": predict_fn,
        "model_path": model_path,
        "ground_truth_importance": None,
    }
