"""
Transfer Learning for VV-ECMO Mortality Prediction
===================================================

Reference implementation accompanying:

    Poette M., Mouysset S., Ruiz D., Alliot J.-M., Vardon F., Minville V.
    "When More Data is Not Better: Physiological Drift Explains Transfer
    Learning Failure in Rare ICU Populations"
    AIME 2026 (24th International Conference on AI in Medicine), Ottawa.

This script reproduces the experimental pipeline reported in the paper:
training mortality prediction models on a Source Domain (mechanically
ventilated patients, D_V, n=5731) and evaluating four learning paradigms
on a Target Domain (VV-ECMO patients, D_E, n=148):

    1. Baseline    -- evaluate the source-trained model on D_V (sanity check)
    2. Direct      -- train from scratch on D_E
    3. Zero-Shot   -- apply the source model directly to D_E (no adaptation)
    4. Fine-Tuning -- continue training the source model on D_E

Three architectures are reported in Table 2 of the paper: XGBoost, Random
Forest, and LSTM. SHAP-based feature importance is then computed on Random
Forest models (one per cohort) to characterize the physiological feature
shift between D_V and D_E.

Notes
-----
The data layer (`load_cohorts`) is a stub. Patient data come from the
Toulouse University Hospital ICCA system and cannot be released; the schema
expected by the rest of the pipeline is documented in the README. Users with
access to a comparable EHR (MIMIC-IV, eICU, or institutional) should
re-implement that single function and the rest of the pipeline runs unchanged.

The deep-learning helpers (LSTM training / fine-tuning / Platt-scaling
temperature calibration) live in `models_toolbox/lstmTimeModified.py`. We
import them here rather than re-implementing them inline to keep the script
focused on the experimental design itself. An InceptionTime backend with the
same API is also available in `models_toolbox/inceptionTimeModified.py` and
can be plugged in trivially.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import polars as pl
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

warnings.filterwarnings("ignore")

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

# Optional deep-learning backend. The wrappers expose:
#   train_lstm_model(X, y, ...) -> (model, T, history, splits)
#   fine_tune_lstm_model(ckpt, X, y, last_k_layers=1, ...) -> same signature
#   evaluate_lstm_on_test(X, y, ckpt, ...) -> (auc, brier, T)
# T is the scalar temperature used for Platt-scaling calibration on the
# validation fold; it is stored inside the checkpoint and applied at
# evaluation time. This matters because raw deep-learning logits tend to be
# under-confident on small target cohorts -- the calibrated probabilities
# give a much more honest Brier score.
try:
    import torch
    from models_toolbox.lstmTimeModified import (
        train_lstm_model,
        fine_tune_lstm_model,
        evaluate_lstm_on_test,
    )
    LSTM_AVAILABLE = True
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    LSTM_AVAILABLE = False
    DEVICE = None


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# 100 reproducible seeds. The small target cohort (n=148) makes single-split
# AUC estimates very noisy; aggregating over 100 random partitions gives a
# stable mean and an honest standard deviation.
N_SEEDS = 100
RNG_FOR_SEEDS = np.random.RandomState(42)
SEEDS: List[int] = RNG_FOR_SEEDS.randint(0, 10_000, N_SEEDS).tolist()

# 19 input features, listed in the paper's Methods section. Vital signs and
# labs are summarized as 4 statistics (mean / sd / min / max) over the first
# 24h after support initiation; static covariates (age, sex) are taken once.
PHYSIOLOGICAL_FEATURES: List[str] = [
    "heart_rate", "spo2", "temperature",
    "systolic_bp", "mean_bp", "diastolic_bp",
    "lactate", "ph", "hco3", "pao2", "paco2", "svo2", "glucose",
    "fio2", "peep", "plateau_pressure",
]
STATIC_FEATURES: List[str] = ["age", "sex_male"]
BINARY_TIME_VARYING: List[str] = ["is_conscious"]  # nursing assessment

# Target test set size. Fixed (rather than 30%) so that the four paradigms
# are scored on samples of identical size in every seed -- this is what makes
# the seed-to-seed variance across paradigms directly comparable.
N_TEST_ECMO = 48


# ---------------------------------------------------------------------------
# Data layer (stub)
# ---------------------------------------------------------------------------

def load_cohorts(
    source_parquet: Path,
    target_parquet: Path,
) -> Tuple[pl.DataFrame, pl.DataFrame]:
    """Load the Source (D_V, ventilated) and Target (D_E, VV-ECMO) cohorts.

    Each parquet is expected in long format with one row per patient-hour:
        encounter_id : int      (unique patient identifier)
        delta_hour   : int      (0..23, hours since support initiation)
        non_survival : bool     (28-day mortality, constant per patient)
        <feature>    : float    (one column per physiological feature)
        <static>     : varies   (age, sex_male, ...)

    Patients are kept only if they have exactly 24 hours of data starting at
    intubation (D_V) or ECMO cannulation (D_E). VV-ECMO patients are excluded
    from D_V to keep the two domains disjoint.
    """
    df_source = pl.read_parquet(source_parquet)
    df_target = pl.read_parquet(target_parquet)
    return df_source, df_target


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def build_aggregated_features(df: pl.DataFrame) -> pl.DataFrame:
    """Collapse the 24h time series into one row per patient.

    For physiological signals we take mean / sd / min / max (the same four
    aggregates used in the paper). Static features are taken once. Time-varying
    binaries are reduced to their proportion-over-24h.

    Returns
    -------
    pl.DataFrame with columns: encounter_id, non_survival, <feature>_<agg>, ...
    """
    aggs = []

    # Physiological signals -> 4 stats each
    for col in PHYSIOLOGICAL_FEATURES:
        if col in df.columns:
            aggs += [
                pl.col(col).mean().alias(f"{col}_mean"),
                pl.col(col).std().alias(f"{col}_sd"),
                pl.col(col).min().alias(f"{col}_min"),
                pl.col(col).max().alias(f"{col}_max"),
            ]

    # Static features -> first value
    for col in STATIC_FEATURES:
        if col in df.columns:
            aggs.append(pl.col(col).first().alias(col))

    # Time-varying binaries -> proportion of hours = 1
    for col in BINARY_TIME_VARYING:
        if col in df.columns:
            aggs.append(pl.col(col).mean().alias(f"{col}_ratio"))

    # Outcome
    aggs.append(pl.col("non_survival").first().alias("non_survival"))

    return df.group_by("encounter_id").agg(aggs)


def build_temporal_tensor(
    df: pl.DataFrame,
    feature_cols: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (N, T=24, F) tensors for the LSTM.

    Patients that do not have exactly 24 hours of data are dropped. The order
    of feature_cols matters (it must be the same for D_V and D_E, otherwise
    the source weights become meaningless on the target).
    """
    df_sorted = df.sort(["encounter_id", "delta_hour"])

    arrays, labels, ids = [], [], []
    for pid in df_sorted["encounter_id"].unique().sort().to_list():
        block = df_sorted.filter(pl.col("encounter_id") == pid)
        if len(block) != 24:
            continue
        arrays.append(block.select(feature_cols).to_numpy().astype(np.float32))
        labels.append(int(block["non_survival"][0]))
        ids.append(pid)

    return np.stack(arrays), np.asarray(labels), np.asarray(ids)


# ---------------------------------------------------------------------------
# Splits and standardization
# ---------------------------------------------------------------------------

def make_splits(
    features_source: pl.DataFrame,
    features_target: pl.DataFrame,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Stratified train/test partitions for both domains.

    Source: 70/30 stratified on mortality.
    Target: fixed test size = N_TEST_ECMO so that all paradigms are scored on
    the same number of held-out ECMO patients across seeds (~32% of D_E).
    """
    src_ids = features_source["encounter_id"].to_numpy()
    src_y = features_source["non_survival"].to_numpy().astype(int)
    train_src, test_src = train_test_split(
        src_ids, test_size=0.3, random_state=seed, stratify=src_y
    )

    tgt_ids = features_target["encounter_id"].to_numpy()
    tgt_y = features_target["non_survival"].to_numpy().astype(int)
    train_tgt, test_tgt = train_test_split(
        tgt_ids,
        test_size=N_TEST_ECMO,
        train_size=len(tgt_ids) - N_TEST_ECMO,
        random_state=seed,
        stratify=tgt_y,
    )

    return {
        "train_source": train_src,
        "test_source": test_src,
        "train_target": train_tgt,
        "test_target": test_tgt,
    }


def materialize_datasets(
    features_source: pl.DataFrame,
    features_target: pl.DataFrame,
    splits: Dict[str, np.ndarray],
) -> Tuple[Dict[str, dict], List[str]]:
    """Build the X/y matrices and standardize.

    Standardization is fit on the source training set only (the largest, most
    stable distribution) and applied to all four splits. Binary columns are
    detected automatically and left untouched.
    """
    all_features = pl.concat([features_source, features_target]).unique(
        subset=["encounter_id"], keep="first"
    )
    feature_cols = [
        c for c in all_features.columns if c not in ("encounter_id", "non_survival")
    ]

    is_binary = []
    for c in feature_cols:
        vals = all_features[c].drop_nulls().unique()
        is_binary.append(
            len(vals) <= 2 and (vals.min() or 0) >= 0 and (vals.max() or 0) <= 1
        )
    scale_mask = np.array([not b for b in is_binary])

    datasets: Dict[str, dict] = {}
    for name, ids in splits.items():
        rows = all_features.filter(pl.col("encounter_id").is_in(ids.tolist()))
        datasets[name] = {
            "X": rows.select(feature_cols).to_numpy(),
            "y": rows["non_survival"].to_numpy().astype(int),
            "ids": rows["encounter_id"].to_numpy(),
        }

    scaler = StandardScaler().fit(datasets["train_source"]["X"][:, scale_mask])
    for ds in datasets.values():
        X = ds["X"].copy()
        X[:, scale_mask] = scaler.transform(X[:, scale_mask])
        ds["X"] = X

    return datasets, feature_cols


# ---------------------------------------------------------------------------
# Class imbalance handling
# ---------------------------------------------------------------------------
#
# Reviewer 2 asked for explicit imbalance numbers. They are:
#   D_V (source, n=5731): 23.1% mortality  ->  scale_pos_weight ~= 3.33
#   D_E (target, n=148):  16.9% mortality  ->  scale_pos_weight ~= 4.92
#
# We weight every model during training:
#   - XGBoost: scale_pos_weight = n_neg / n_pos, recomputed per training fold
#   - Random Forest: class_weight='balanced'
#   - LSTM: BCEWithLogitsLoss(pos_weight = n_neg / n_pos), computed inside
#           the train/fine_tune wrappers in models_toolbox.
#
# No oversampling or SMOTE: with only ~100 training patients in D_E, synthetic
# samples in a 76-dimensional aggregated feature space tend to inflate test-set
# AUC without adding generalizable signal.

def compute_pos_weight(y: np.ndarray) -> float:
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    return float(n_neg) / max(n_pos, 1)


# ---------------------------------------------------------------------------
# Classical models -- training and fine-tuning
# ---------------------------------------------------------------------------

# XGBoost hyperparameters. Kept conservative because the target cohort is
# small; deeper trees would overfit immediately on n_train ~= 100.
_XGB_BASE = dict(
    objective="binary:logistic",
    eval_metric="auc",
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    verbosity=0,
)


def train_xgboost_from_scratch(
    X: np.ndarray, y: np.ndarray, seed: int, num_rounds: int = 100,
) -> xgb.Booster:
    """Standard XGBoost training (Baseline and Direct paradigms)."""
    params = {**_XGB_BASE, "scale_pos_weight": compute_pos_weight(y), "seed": seed}
    return xgb.train(params, xgb.DMatrix(X, label=y), num_boost_round=num_rounds)


def fine_tune_xgboost(
    base_model: xgb.Booster,
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    num_rounds: int = 100,
) -> xgb.Booster:
    """XGBoost fine-tuning via the `update` process type.

    Strategy (this is the explicit answer to Reviewer 2's point #2):
      - We do NOT add new trees on top of the source model. Instead we use
        XGBoost's `process_type='update'` with `updater='refresh'`, which
        re-walks the existing trees on the target data and updates the leaf
        values so that they minimize the loss on D_E. The tree structure
        learned from D_V is preserved; only the predictions are recalibrated.
      - Learning rate is reduced from 0.05 to 0.02 to limit the magnitude of
        the leaf-value updates (small target cohort -> small steps).
      - scale_pos_weight is recomputed on the target labels.
    """
    params = {
        **_XGB_BASE,
        "scale_pos_weight": compute_pos_weight(y),
        "seed": seed,
        "process_type": "update",
        "updater": "refresh",
        "refresh_leaf": True,
        "learning_rate": 0.02,
    }
    return xgb.train(
        params, xgb.DMatrix(X, label=y),
        num_boost_round=num_rounds, xgb_model=base_model,
    )


def train_random_forest_from_scratch(
    X: np.ndarray, y: np.ndarray, seed: int,
) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",
        n_jobs=-1,
        random_state=seed,
    ).fit(X, y)


def fine_tune_random_forest(
    base_model: RandomForestClassifier,
    X: np.ndarray, y: np.ndarray, seed: int,
) -> RandomForestClassifier:
    """Random Forest fine-tuning via warm_start.

    The source-trained forest already contains 100 trees. We grow 50 more
    trees on the target data (warm_start=True, n_estimators=150). The
    original 100 trees are not modified -- only the 50 new ones see D_E.
    Final predictions average all 150 trees, which softly down-weights the
    source signal while injecting target-specific decisions.
    """
    base_model.set_params(warm_start=True, n_estimators=150, random_state=seed)
    base_model.fit(X, y)
    return base_model


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_classical(
    model, X_test: np.ndarray, y_test: np.ndarray, kind: str,
) -> Tuple[float, float]:
    """Return (AUROC, Brier score) for an XGBoost or sklearn model."""
    if kind == "xgb":
        y_prob = model.predict(xgb.DMatrix(X_test))
    else:
        y_prob = model.predict_proba(X_test)[:, 1]
    return roc_auc_score(y_test, y_prob), brier_score_loss(y_test, y_prob)


# ---------------------------------------------------------------------------
# Main experimental loop -- the four paradigms over 100 seeds
# ---------------------------------------------------------------------------

def run_one_seed(
    features_source: pl.DataFrame,
    features_target: pl.DataFrame,
    temporal_source: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    temporal_target: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    seed: int,
    output_dir: Path,
) -> Dict[str, float]:
    """One full pass: build splits, train all paradigms, return AUC dict."""
    splits = make_splits(features_source, features_target, seed)
    datasets, _ = materialize_datasets(features_source, features_target, splits)

    out: Dict[str, float] = {"seed": seed}

    # ------- XGBoost ---------------------------------------------------
    src_model = train_xgboost_from_scratch(
        datasets["train_source"]["X"], datasets["train_source"]["y"], seed
    )
    out["xgb_baseline_auc"], _ = evaluate_classical(
        src_model, datasets["test_source"]["X"], datasets["test_source"]["y"], "xgb"
    )
    out["xgb_zeroshot_auc"], _ = evaluate_classical(
        src_model, datasets["test_target"]["X"], datasets["test_target"]["y"], "xgb"
    )

    direct_model = train_xgboost_from_scratch(
        datasets["train_target"]["X"], datasets["train_target"]["y"], seed
    )
    out["xgb_direct_auc"], _ = evaluate_classical(
        direct_model, datasets["test_target"]["X"], datasets["test_target"]["y"], "xgb"
    )

    ft_model = fine_tune_xgboost(
        src_model, datasets["train_target"]["X"], datasets["train_target"]["y"], seed
    )
    out["xgb_finetune_auc"], _ = evaluate_classical(
        ft_model, datasets["test_target"]["X"], datasets["test_target"]["y"], "xgb"
    )

    # ------- Random Forest ---------------------------------------------
    rf_src = train_random_forest_from_scratch(
        datasets["train_source"]["X"], datasets["train_source"]["y"], seed
    )
    out["rf_baseline_auc"], _ = evaluate_classical(
        rf_src, datasets["test_source"]["X"], datasets["test_source"]["y"], "sk"
    )
    out["rf_zeroshot_auc"], _ = evaluate_classical(
        rf_src, datasets["test_target"]["X"], datasets["test_target"]["y"], "sk"
    )

    rf_direct = train_random_forest_from_scratch(
        datasets["train_target"]["X"], datasets["train_target"]["y"], seed
    )
    out["rf_direct_auc"], _ = evaluate_classical(
        rf_direct, datasets["test_target"]["X"], datasets["test_target"]["y"], "sk"
    )

    rf_ft = fine_tune_random_forest(
        rf_src, datasets["train_target"]["X"], datasets["train_target"]["y"], seed
    )
    out["rf_finetune_auc"], _ = evaluate_classical(
        rf_ft, datasets["test_target"]["X"], datasets["test_target"]["y"], "sk"
    )

    # ------- LSTM (optional) -------------------------------------------
    if LSTM_AVAILABLE and temporal_source is not None and temporal_target is not None:
        out.update(_run_lstm_paradigms(
            temporal_source, temporal_target, splits, seed, output_dir,
        ))

    return out


def _run_lstm_paradigms(
    temporal_source: Tuple[np.ndarray, np.ndarray, np.ndarray],
    temporal_target: Tuple[np.ndarray, np.ndarray, np.ndarray],
    splits: Dict[str, np.ndarray],
    seed: int,
    output_dir: Path,
) -> Dict[str, float]:
    """LSTM Baseline / Zero-Shot / Direct / Fine-Tuning.

    The architecture (defined in models_toolbox.lstmTimeModified) is a 2-layer
    bidirectional LSTM with hidden_size=128, LayerNorm + dropout 0.2 on the
    pooled hidden state, and a linear classifier head. Source training: up to
    100 epochs with early stopping (patience=10) on stratified 80/20 internal
    validation, Adam + cosine annealing, gradient clipping at 1.0.

    Fine-tuning recipe (this is the answer to Reviewer 2's point #2 for the
    LSTM): we use a SHALLOW fine-tuning with `last_k_layers=1`, meaning the
    weights of the first LSTM layer are FROZEN and only the second LSTM layer
    plus the classifier head are updated on D_E. This is the conservative
    choice for very small target cohorts -- full-network fine-tuning on n=100
    patients catastrophically forgets the source representations. Learning
    rate is divided by 5 (1e-3 -> 2e-4), max 50 epochs, patience=8.

    Both training and fine-tuning end with Platt-scaling temperature
    calibration on the internal validation fold (single scalar T fit by L-BFGS
    on the BCE loss). T is stored in the checkpoint and applied at evaluation
    time, which keeps Brier scores comparable across paradigms despite the
    different output-distribution shifts caused by fine-tuning.

    Class imbalance: BCEWithLogitsLoss is weighted by `pos_weight = n_neg/n_pos`
    on the active training fold, recomputed automatically inside the wrappers.
    """
    X_src_full, y_src_full, ids_src = temporal_source
    X_tgt_full, y_tgt_full, ids_tgt = temporal_target

    def by_id(X, y, ids, wanted):
        idx = np.isin(ids, wanted)
        return X[idx], y[idx]

    X_src_tr, y_src_tr = by_id(X_src_full, y_src_full, ids_src, splits["train_source"])
    X_src_te, y_src_te = by_id(X_src_full, y_src_full, ids_src, splits["test_source"])
    X_tgt_tr, y_tgt_tr = by_id(X_tgt_full, y_tgt_full, ids_tgt, splits["train_target"])
    X_tgt_te, y_tgt_te = by_id(X_tgt_full, y_tgt_full, ids_tgt, splits["test_target"])

    src_ckpt = output_dir / f"lstm_source_seed{seed}.pt"
    tgt_ckpt = output_dir / f"lstm_direct_seed{seed}.pt"
    ft_ckpt = output_dir / f"lstm_finetune_seed{seed}.pt"

    out: Dict[str, float] = {}

    # 1. Source model
    train_lstm_model(
        X_src_tr, y_src_tr,
        epochs=100, patience=10,
        save_best_path=str(src_ckpt),
        device=DEVICE, progress=False,
    )
    auc_b, _, _ = evaluate_lstm_on_test(
        X_src_te, y_src_te, str(src_ckpt), device=DEVICE,
    )
    out["lstm_baseline_auc"] = auc_b

    # 2. Zero-shot: same source checkpoint, evaluated on the target test set
    auc_z, _, _ = evaluate_lstm_on_test(
        X_tgt_te, y_tgt_te, str(src_ckpt), device=DEVICE,
    )
    out["lstm_zeroshot_auc"] = auc_z

    # 3. Direct: train from scratch on the target only
    train_lstm_model(
        X_tgt_tr, y_tgt_tr,
        epochs=100, patience=10,
        save_best_path=str(tgt_ckpt),
        device=DEVICE, progress=False,
    )
    auc_d, _, _ = evaluate_lstm_on_test(
        X_tgt_te, y_tgt_te, str(tgt_ckpt), device=DEVICE,
    )
    out["lstm_direct_auc"] = auc_d

    # 4. Fine-tuning: load source, unfreeze last LSTM layer + classifier head
    fine_tune_lstm_model(
        str(src_ckpt), X_tgt_tr, y_tgt_tr,
        last_k_layers=1, train_linear=True,
        epochs=50, patience=8, lr=2e-4,
        save_best_path=str(ft_ckpt),
        device=DEVICE, progress=False,
    )
    auc_f, _, _ = evaluate_lstm_on_test(
        X_tgt_te, y_tgt_te, str(ft_ckpt), device=DEVICE,
    )
    out["lstm_finetune_auc"] = auc_f

    return out


# ---------------------------------------------------------------------------
# SHAP analysis -- physiological decoupling (Figure 1)
# ---------------------------------------------------------------------------

def shap_feature_importance(
    features_source: pl.DataFrame,
    features_target: pl.DataFrame,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Train one RF per cohort, return mean |SHAP| per feature.

    This produces the data behind Figure 1 of the paper. We deliberately
    train two separate models (one on D_V, one on D_E) rather than running
    the source model on the target -- the goal is to show what each cohort's
    mortality signal looks like in isolation, not to characterize transfer
    failure (that's what the AUC table does).
    """
    if not SHAP_AVAILABLE:
        raise RuntimeError("shap is not installed")

    splits = make_splits(features_source, features_target, seed)
    datasets, feature_names = materialize_datasets(
        features_source, features_target, splits
    )

    rf_src = train_random_forest_from_scratch(
        datasets["train_source"]["X"], datasets["train_source"]["y"], seed
    )
    rf_tgt = train_random_forest_from_scratch(
        datasets["train_target"]["X"], datasets["train_target"]["y"], seed
    )

    # Mean |SHAP| over the test set, normalized so columns sum to 1
    def importance(model, X):
        sv = shap.TreeExplainer(model).shap_values(X)
        # Binary classifiers may return either a single array or a list of
        # two (one per class). Take the positive-class contribution.
        if isinstance(sv, list):
            sv = sv[1]
        imp = np.abs(sv).mean(axis=0)
        return imp / imp.sum()

    return {
        "feature_names": np.array(feature_names),
        "importance_source": importance(rf_src, datasets["test_source"]["X"]),
        "importance_target": importance(rf_tgt, datasets["test_target"]["X"]),
    }


# ---------------------------------------------------------------------------
# Aggregation across seeds
# ---------------------------------------------------------------------------

def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Mean +/- std across seeds for each AUC column."""
    metric_cols = [c for c in results.columns if c.endswith("_auc")]
    summary = pd.DataFrame({
        "metric": metric_cols,
        "mean": [results[c].mean() for c in metric_cols],
        "std": [results[c].std() for c in metric_cols],
        "n_seeds": [results[c].notna().sum() for c in metric_cols],
    })
    return summary.sort_values("metric").reset_index(drop=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Reproduce the AIME 2026 transfer-learning experiment."
    )
    parser.add_argument(
        "--source", type=Path, required=True,
        help="Parquet with the ventilated cohort (D_V).",
    )
    parser.add_argument(
        "--target", type=Path, required=True,
        help="Parquet with the VV-ECMO cohort (D_E).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("./results"),
        help="Where to write CSVs and model checkpoints.",
    )
    parser.add_argument(
        "--n-seeds", type=int, default=N_SEEDS,
        help="Number of random seeds (default: 100).",
    )
    parser.add_argument(
        "--skip-lstm", action="store_true",
        help="Skip the LSTM paradigms (faster -- classical models only).",
    )
    parser.add_argument(
        "--shap-only", action="store_true",
        help="Skip the AUC loop, just regenerate the SHAP importance arrays.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading cohorts...")
    df_src, df_tgt = load_cohorts(args.source, args.target)
    feat_src = build_aggregated_features(df_src)
    feat_tgt = build_aggregated_features(df_tgt)
    print(f"  D_V (ventilated): {len(feat_src)} patients")
    print(f"  D_E (VV-ECMO):    {len(feat_tgt)} patients")

    if args.shap_only:
        print("Running SHAP analysis only...")
        shap_out = shap_feature_importance(feat_src, feat_tgt)
        np.savez(args.output_dir / "shap_importance.npz", **shap_out)
        print(f"  Saved -> {args.output_dir / 'shap_importance.npz'}")
        return

    # Pre-build the temporal tensors once (they don't depend on the seed).
    temporal_src = temporal_tgt = None
    if LSTM_AVAILABLE and not args.skip_lstm:
        print("Building temporal tensors for LSTM...")
        feat_cols = [c for c in df_src.columns
                     if c not in ("encounter_id", "delta_hour", "non_survival")
                     and df_src.schema[c] in (pl.Float32, pl.Float64,
                                              pl.Int8, pl.Int16,
                                              pl.Int32, pl.Int64)]
        temporal_src = build_temporal_tensor(df_src, feat_cols)
        temporal_tgt = build_temporal_tensor(df_tgt, feat_cols)

    print(f"Running {args.n_seeds} seeds...")
    rows = []
    for i, seed in enumerate(SEEDS[:args.n_seeds]):
        if i % 10 == 0:
            print(f"  seed {i + 1}/{args.n_seeds}")
        rows.append(run_one_seed(
            feat_src, feat_tgt,
            temporal_src, temporal_tgt,
            seed, args.output_dir,
        ))

    results = pd.DataFrame(rows)
    results.to_csv(args.output_dir / "auc_per_seed.csv", index=False)

    summary = summarize(results)
    summary.to_csv(args.output_dir / "auc_summary.csv", index=False)

    print("\nFinal AUC summary (mean +/- std over seeds):")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    if SHAP_AVAILABLE:
        print("\nRunning SHAP analysis (single seed = 42)...")
        shap_out = shap_feature_importance(feat_src, feat_tgt)
        np.savez(args.output_dir / "shap_importance.npz", **shap_out)
        print(f"  Saved -> {args.output_dir / 'shap_importance.npz'}")


if __name__ == "__main__":
    main()
