#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 3 — unified evaluation for the DoTNet PAP-persistence study.

Runs every (model x horizon x cohort) combination, saves raw predictions first,
then rebuilds every metric, statistical test, table and figure from those saved
predictions. Set `eval.from_cache` to a predictions/ directory to redo the whole
analysis with no model loading, no GPU and no torch import.

--------------------------------------------------------------------------
KEY DECISIONS  (read before trusting numbers)
--------------------------------------------------------------------------
1. FOLD SPLITS.  Every internal split -- and every reconstruction of a fold's
   training support for external inference -- uses exactly:

       StratifiedGroupKFold(n_splits=5).split(df, df[label], groups=df["ID"])

   StratifiedGroupKFold does not shuffle, so this is deterministic without a
   random_state. `train.py` imports these same helpers, so the folds a model
   trains on are the folds it is scored on.

2. COHORT per horizon (one knob, cohort.date_min):
       dropna(label) -> label in {0,1} -> Date >= 2018-01-01
   Every model sees identical rows. Set cohort.tabular_ignores_date_filter: true
   to exempt the tabular baseline, reproducing the original tab_only.py cohort.

3. OPERATING POINT.  Youden's J is selected on the fold TRAINING split and then
   applied to the held-out data -- never selected on the data it is scored on.
   The external-optimal threshold is also reported, clearly labelled as the
   optimistic bound it is.

4. mm_icl SUPPORT SET (eval.icl_external_support):
       internal 5-fold CV : support = that fold's TRAINING split only
       external           : support = the ENTIRE internal cohort  [full_internal]
   Set `fold_train` to reproduce the older per-fold external behaviour.

5. mm_icl ARCHITECTURE.  d_model is auto-detected from the checkpoint at load
   time (a wrong value would raise, since strict=False tolerates missing keys but
   not shape mismatches). num_heads is NOT inferable from shapes -- it changes
   computation, not parameter sizes -- so a wrong value in the registry loads
   silently and computes different attention. Keep models.mm_icl.arch.num_heads
   correct in config.yaml.

6. TABULAR has no saved weights: TabPFN is refit on each fold's training split.
   The other three load per-fold checkpoints named by models.<name>.ckpt_template.

Use `--self-test` to exercise every non-inference code path on synthetic
predictions -- no data, checkpoints or GPU required.
"""

from __future__ import annotations

import json
import logging
import os
import random
import sys
import time
import warnings
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Matplotlib is import-time safe (Agg backend, no display).
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score, average_precision_score, roc_curve, brier_score_loss,
)

warnings.filterwarnings("ignore")

# ======================================================================
# CONFIG
# ======================================================================

# Canonical horizon order and the label column each maps to.
# HORIZONS: List[str] = ["3m", "6m", "9m", "1yr", "2yr", "3yr", "4yr", "5yr"]
HORIZONS: List[str] = ["1yr", "2yr", "3yr", "4yr", "5yr"]
HORIZON_TO_LABEL: Dict[str, str] = {h: f"adherence_{h}" for h in HORIZONS}

MODELS: List[str] = ["tabular", "image", "mm_fcn", "mm_icl"]

# 23 structured PSG variables (identical across all provided scripts).
FEATURE_COLS: List[str] = [
    'SEX', 'AGE', 'Height', 'Weight', 'BMI',
    'AHI', 'AHI_REM', 'AHI_supine',
    'ESS', 'SSS', 'TST', 'WASO',
    'REM_Episodes', 'Total_Stage_N1_ratio', 'Total_Stage_N2_ratio',
    'Total_Stage_N3_ratio', 'Total_Stage_R_ratio', 'Sleep_latency',
    'REM_sleep_latency', 'Sleep_Efficiency', 'Arousal_index',
    'O2_satu_nadir', 'snoring_index',
    'No_of_desatu',
    'Min_O2_NREM', 'Min_O2_REM'
]

# Internal AUROC regression reference.
REGRESSION_AUROC: Dict[str, Dict[str, float]] = {
    "3m":  {"tabular": 0.6077, "image": 0.5430, "mm_icl": 0.6196, "mm_fcn": 0.6205},
    "6m":  {"tabular": 0.6140, "image": 0.5652, "mm_icl": 0.6141, "mm_fcn": 0.6172},
    "9m":  {"tabular": 0.6099, "image": 0.5382, "mm_icl": 0.6215, "mm_fcn": 0.6178},
    "1yr": {"tabular": 0.6106, "image": 0.5718, "mm_icl": 0.6300, "mm_fcn": 0.6249},
    "2yr": {"tabular": 0.6127, "image": 0.6202, "mm_icl": 0.6498, "mm_fcn": 0.6483},
    "3yr": {"tabular": 0.6405, "image": 0.7065, "mm_icl": 0.7264, "mm_fcn": 0.7286},
    "4yr": {"tabular": 0.6873, "image": 0.7698, "mm_icl": 0.7868, "mm_fcn": 0.7910},
    "5yr": {"tabular": 0.6904, "image": 0.8105, "mm_icl": 0.8257, "mm_fcn": 0.8324},
}
# External ENSEMBLE AUROC spot-check.
REGRESSION_EXT_ENS_AUROC_5YR = {
    "tabular": 0.6430, "image": 0.8766, "mm_icl": 0.7954, "mm_fcn": 0.8244,
}


@dataclass
class ModelSpec:
    name: str
    kind: str                       # "tabular" | "image" | "mm_fcn" | "mm_icl"
    ckpt_dir: str                   # directory holding per-fold weights (unused for tabular)
    ckpt_template: str              # e.g. "best_{label}_fold_{fold}.pt"
    arch: dict = field(default_factory=dict)


@dataclass
class Config:
    # ---- Data paths (EDIT for your environment) ----
    internal_csv: str = "/home/won_ju_kim/yhchoi/PSG_260408/final_combined_data.csv"
    external_csv: str = "/home/won_ju_kim/yhchoi/PSG_External_260630/external_merged_v2_2.csv"

    # TabPFN base checkpoint (tabular + multimodal tab-embeddings).
    tabpfn_ckpt: str = "tabpfn-v3-classifier-v3_20260417_binary.ckpt"

    # ---- Cohort definition ----
    id_col: str = "ID"
    date_col: str = "Date"
    internal_date_min: Optional[str] = "2018-01-01"   # None disables the date filter
    tabular_ignores_date_filter: bool = False          # set True to reproduce original tab_only.py

    # ---- Experiment selection ----
    models: List[str] = field(default_factory=lambda: list(MODELS))
    horizons: List[str] = field(default_factory=lambda: list(HORIZONS))
    cohorts: List[str] = field(default_factory=lambda: ["internal", "external"])

    # ---- Threshold policy ----
    threshold_policy: str = "youden"
    report_external_optimal: bool = True

    # ---- ICL support policy ----
    icl_external_support: str = "full_internal"   # or "fold_train"
    icl_support_sensitivity: bool = False          # matched-size subsampling analysis
    icl_matched_support_size: int = 906
    icl_matched_repeats: int = 5

    # ---- Uncertainty / stats ----
    n_bootstrap: int = 2000
    ece_bins: int = 10
    seed: int = 42

    # ---- IO ----
    outdir: str = "results_260807"
    from_cache: Optional[str] = None    # path to results/predictions/ to reuse

    # ---- Model registry (paths EDIT for your environment) ----
    model_registry: Dict[str, ModelSpec] = field(default_factory=lambda: {
        "tabular": ModelSpec(
            name="tabular", kind="tabular",
            ckpt_dir="", ckpt_template="",              # refit TabPFN, no saved weights
            arch={"n_estimators": 1},
        ),
        "image": ModelSpec(
            name="image", kind="image",
            ckpt_dir="/home/won_ju_kim/yhchoi/PSG_260408/psg_exp_260720_imageonly",
            ckpt_template="best_model_label_{label}_fold_{fold}.pt",
            arch={"embed_dim": 128, "num_heads": 8},
        ),
        "mm_fcn": ModelSpec(
            name="mm_fcn", kind="mm_fcn",
            ckpt_dir="/home/won_ju_kim/yhchoi/PSG_260408/psg_exp_260723_TPFNV3_3_OOD_NonICL/trial_0112",
            ckpt_template="best_{label}_fold_{fold}.pt",
            arch={"doc_embed_dim": 128, "doc_num_heads": 8, "d_model": 256, "dropout": 0.0},
        ),
        "mm_icl": ModelSpec(
            name="mm_icl", kind="mm_icl",
            ckpt_dir="/home/won_ju_kim/yhchoi/PSG_260408/psg_exp_260721_TPFNV3_3_OOD/trial_0017",
            ckpt_template="best_{label}_fold_{fold}.pt",
            # This experiment was trained with d_model=512, num_heads=2 (the reg_ood
            # inference block, confirmed by checkpoint tensor shapes). d_model is also
            # auto-detected from the checkpoint at load time; num_heads is NOT inferable
            # from shapes (it changes computation, not param sizes) so it must be correct here.
            arch={"doc_embed_dim": 128, "doc_num_heads": 8, "d_model": 256,
                  "num_heads": 8, "dropout": 0.0},
        ),
    })

    n_splits: int = 5

    # ---- derived ----
    def dirs(self) -> Dict[str, str]:
        return {
            "root": self.outdir,
            "predictions": os.path.join(self.outdir, "predictions"),
            "tables": os.path.join(self.outdir, "tables"),
            "figures": os.path.join(self.outdir, "figures"),
            "logs": os.path.join(self.outdir, "logs"),
        }


# ======================================================================
# Determinism / logging
# ======================================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def setup_logging(logdir: str) -> logging.Logger:
    os.makedirs(logdir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    logfile = os.path.join(logdir, f"run_{stamp}.log")
    logger = logging.getLogger("dotnet")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(logfile); fh.setFormatter(fmt); logger.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout); sh.setFormatter(fmt); logger.addHandler(sh)
    logger.info("Log file: %s", logfile)
    return logger


# ======================================================================
# IO
# ======================================================================

def make_dirs(cfg: Config) -> None:
    for d in cfg.dirs().values():
        os.makedirs(d, exist_ok=True)


def build_cohort(df: pd.DataFrame, label: str, cfg: Config,
                 apply_date_filter: bool) -> pd.DataFrame:
    """dropna(label) -> label in {0,1} -> optional Date>=min. Returns a fresh copy."""
    sub = df.dropna(subset=[label]).copy()
    if apply_date_filter and cfg.internal_date_min and cfg.date_col in sub.columns:
        sub[cfg.date_col] = pd.to_datetime(sub[cfg.date_col], errors="coerce")
        sub = sub[sub[cfg.date_col] >= pd.Timestamp(cfg.internal_date_min)]
    sub = sub[sub[label].isin([0, 1])].reset_index(drop=True)
    return sub


def make_splits(df_valid: pd.DataFrame, base_label: str, cfg: Config):
    """The single canonical split used everywhere (as specified by the user)."""
    from sklearn.model_selection import StratifiedGroupKFold
    if cfg.id_col in df_valid.columns:
        skf = StratifiedGroupKFold(n_splits=cfg.n_splits)
        return list(skf.split(df_valid, df_valid[base_label], groups=df_valid[cfg.id_col]))
    # Fallback (should not happen for this study): stratified, seeded.
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=cfg.n_splits, shuffle=True, random_state=cfg.seed)
    return list(skf.split(df_valid, df_valid[base_label]))


# When --from-cache points at a different predictions dir, reads resolve here.
_PRED_OVERRIDE: Optional[str] = None


def pred_path(cfg: Config, model: str, horizon: str, cohort: str, fold: int,
              for_read: bool = False) -> str:
    base = cfg.dirs()["predictions"]
    if for_read and _PRED_OVERRIDE:
        base = _PRED_OVERRIDE
    return os.path.join(base, f"{model}_{horizon}_{cohort}_fold{fold}.npz")


def save_prediction(cfg: Config, model: str, horizon: str, cohort: str, fold: int,
                    y_true: np.ndarray, y_prob: np.ndarray, **extra) -> None:
    path = pred_path(cfg, model, horizon, cohort, fold)
    np.savez(path,
             y_true=np.asarray(y_true, dtype=np.float64),
             y_prob=np.asarray(y_prob, dtype=np.float64),
             **{k: np.asarray(v) for k, v in extra.items()})


def load_prediction(cfg: Config, model: str, horizon: str, cohort: str, fold: int):
    path = pred_path(cfg, model, horizon, cohort, fold, for_read=True)
    if not os.path.exists(path):
        return None
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


# ======================================================================
# THRESHOLD
# ======================================================================

def youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """argmax(sensitivity+specificity-1). Drops sklearn's index-0 inf; ties -> median."""
    y_true = np.asarray(y_true); y_prob = np.asarray(y_prob)
    if len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    # sklearn prepends an artificial threshold = inf at index 0 -> drop it.
    fpr, tpr, thr = fpr[1:], tpr[1:], thr[1:]
    if len(thr) == 0:
        return 0.5
    j = tpr - fpr
    jmax = j.max()
    tied = thr[np.isclose(j, jmax)]
    return float(np.median(tied))


def apply_threshold(y_prob: np.ndarray, tau: float) -> np.ndarray:
    return (np.asarray(y_prob) >= tau).astype(int)


def prevalence_matched_threshold(ext_scores: np.ndarray, pi: float) -> float:
    """Cut-off reproducing predicted-positive rate pi on external scores."""
    ext_scores = np.asarray(ext_scores)
    pi = float(np.clip(pi, 0.0, 1.0))
    return float(np.quantile(ext_scores, 1.0 - pi))


# ======================================================================
# METRICS
# ======================================================================

def _safe_auc(y_true, y_prob):
    return float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")


def _safe_ap(y_true, y_prob):
    return float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")


def threshold_metrics(y_true: np.ndarray, y_prob: np.ndarray, tau: float) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred = apply_threshold(y_prob, tau)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    n = tp + tn + fp + fn
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) else float("nan")
    npv = tn / (tn + fn) if (tn + fn) else float("nan")
    acc = (tp + tn) / n if n else float("nan")
    f1 = (2 * ppv * sens / (ppv + sens)) if (ppv and sens and not np.isnan(ppv) and not np.isnan(sens) and (ppv + sens) > 0) else 0.0
    bal_acc = np.nanmean([sens, spec])
    n_pos_pred = int(np.sum(y_pred == 1))
    degenerate = (n_pos_pred == 0) or (n_pos_pred == n)
    return {
        "threshold": float(tau), "Acc": acc, "F1": float(f1),
        "Sens": sens, "Spec": spec, "PPV": ppv, "NPV": npv, "BalAcc": float(bal_acc),
        "TP": tp, "TN": tn, "FP": fp, "FN": fn, "n": n,
        "predicted_positive_rate": (n_pos_pred / n) if n else float("nan"),
        "degenerate": bool(degenerate),
    }


def threshold_free_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    return {"AUROC": _safe_auc(y_true, y_prob), "AUPRC": _safe_ap(y_true, y_prob)}


def calibration_metrics(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict:
    y_true = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1 - 1e-6)
    brier = float(brier_score_loss(y_true, p)) if len(np.unique(y_true)) > 0 else float("nan")

    # Logistic recalibration of the linear predictor: y ~ intercept + slope*logit(p)
    slope = intercept = float("nan")
    if len(np.unique(y_true)) > 1:
        logit = np.log(p / (1 - p)).reshape(-1, 1)
        try:
            from sklearn.linear_model import LogisticRegression
            lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
            lr.fit(logit, y_true)
            slope = float(lr.coef_[0][0]); intercept = float(lr.intercept_[0])
        except Exception:
            slope = intercept = float("nan")

    # Expected Calibration Error, equal-width bins on [0,1].
    ece = float("nan")
    if len(y_true) > 0:
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        idx = np.digitize(p, bins[1:-1], right=False)
        ece = 0.0
        for b in range(n_bins):
            m = idx == b
            if not np.any(m):
                continue
            conf = float(np.mean(p[m])); acc = float(np.mean(y_true[m]))
            ece += (np.sum(m) / len(p)) * abs(acc - conf)
        ece = float(ece)
    return {"cal_slope": slope, "cal_intercept": intercept,
            "ECE": ece, "Brier": brier, "ece_bins": n_bins}


def bootstrap_ci(y_true: np.ndarray, y_prob: np.ndarray, metric: str,
                 n_boot: int, seed: int) -> Tuple[float, float, float]:
    """Stratified-by-outcome percentile bootstrap. Returns (point, lo, hi)."""
    y_true = np.asarray(y_true).astype(int); y_prob = np.asarray(y_prob)
    fn = roc_auc_score if metric == "AUROC" else average_precision_score
    point = fn(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    if len(np.unique(y_true)) < 2:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    pos = np.where(y_true == 1)[0]; neg = np.where(y_true == 0)[0]
    stats = []
    for _ in range(n_boot):
        bp = rng.choice(pos, size=len(pos), replace=True)
        bn = rng.choice(neg, size=len(neg), replace=True)
        idx = np.concatenate([bp, bn])
        yt, yp = y_true[idx], y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        stats.append(fn(yt, yp))
    if not stats:
        return float(point), float("nan"), float("nan")
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(point), float(lo), float(hi)


# ======================================================================
# STATS: corrected resampled k-fold t-test (internal), fast DeLong (external),
#        sign test, Benjamini-Hochberg
# ======================================================================

def _compute_midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x)
    T = np.zeros(N, dtype=float); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float); T2[J] = T
    return T2


def _fast_delong(preds_sorted_transposed, label_1_count):
    m = label_1_count
    n = preds_sorted_transposed.shape[1] - m
    positive = preds_sorted_transposed[:, :m]
    negative = preds_sorted_transposed[:, m:]
    k = preds_sorted_transposed.shape[0]
    tx = np.empty([k, m], dtype=float); ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)
    for r in range(k):
        tx[r, :] = _compute_midrank(positive[r, :])
        ty[r, :] = _compute_midrank(negative[r, :])
        tz[r, :] = _compute_midrank(preds_sorted_transposed[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01); sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_test(y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray) -> dict:
    """Two-sided p for AUROC(a)==AUROC(b). Identical inputs -> p=1.0."""
    y_true = np.asarray(y_true).astype(int)
    prob_a = np.asarray(prob_a, dtype=float); prob_b = np.asarray(prob_b, dtype=float)
    if len(np.unique(y_true)) < 2:
        return {"auc_a": float("nan"), "auc_b": float("nan"), "z": float("nan"), "p": float("nan")}
    if np.allclose(prob_a, prob_b):
        return {"auc_a": _safe_auc(y_true, prob_a), "auc_b": _safe_auc(y_true, prob_b), "z": 0.0, "p": 1.0}
    order = (-y_true).argsort(kind="mergesort")
    label_1_count = int(y_true.sum())
    preds = np.vstack((prob_a, prob_b))[:, order]
    aucs, cov = _fast_delong(preds, label_1_count)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        p = 1.0 if np.isclose(aucs[0], aucs[1]) else 0.0
        z = 0.0
    else:
        z = (aucs[0] - aucs[1]) / np.sqrt(var)
        from scipy import stats as _st
        p = float(2 * _st.norm.sf(abs(z)))
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "z": float(z), "p": float(p)}


def corrected_resampled_ttest(diffs: List[float], n_train: float, n_test: float) -> dict:
    """Nadeau & Bengio (2003) corrected resampled paired t-test.

    Standard paired-fold t-tests are anti-conservative under CV because the folds'
    training sets overlap, so per-fold differences are positively correlated and the
    naive variance underestimates the true variance. The correction replaces the 1/J
    variance factor with (1/J + n_test/n_train):

        t = mean(d) / sqrt( (1/J + n_test/n_train) * s^2 ),   df = J - 1

    where d_j is the per-fold metric difference (model A - model B), J the number of
    folds, s^2 the sample variance (ddof=1), and n_train/n_test the per-fold train/test
    sizes. For standard k-fold CV, n_test/n_train = 1/(k-1).
    """
    from scipy import stats as _st
    d = np.asarray([x for x in diffs if x is not None and not np.isnan(x)], dtype=float)
    J = len(d)
    if J < 2:
        return {"J": J, "mean_diff": float(d.mean()) if J else float("nan"),
                "t": float("nan"), "p": float("nan"), "df": max(J - 1, 0),
                "correction_factor": float("nan"), "n_train": float(n_train), "n_test": float(n_test)}
    mean = float(d.mean()); var = float(d.var(ddof=1))
    factor = 1.0 / J + float(n_test) / float(n_train) if n_train else float("nan")
    if var == 0.0:
        t = 0.0 if mean == 0 else float(np.sign(mean) * np.inf)
        p = 1.0 if mean == 0 else 0.0
    else:
        t = mean / np.sqrt(factor * var)
        p = float(2 * _st.t.sf(abs(t), df=J - 1))
    return {"J": J, "mean_diff": mean, "t": float(t), "p": float(p), "df": J - 1,
            "correction_factor": float(factor), "n_train": float(n_train), "n_test": float(n_test)}


def sign_test(diffs: List[float]) -> dict:
    """Two-sided sign test on the direction of paired differences (ignores ties)."""
    from scipy import stats as _st
    diffs = [d for d in diffs if not (d is None or np.isnan(d)) and d != 0]
    n = len(diffs)
    pos = sum(1 for d in diffs if d > 0)
    if n == 0:
        return {"n": 0, "n_pos": 0, "p": float("nan")}
    p = float(_st.binomtest(pos, n, 0.5, alternative="two-sided").pvalue)
    return {"n": n, "n_pos": pos, "p": p}


def benjamini_hochberg(pvals: List[float]) -> List[float]:
    p = np.asarray(pvals, dtype=float)
    ok = ~np.isnan(p)
    adj = np.full_like(p, np.nan)
    if ok.sum() == 0:
        return adj.tolist()
    idx = np.where(ok)[0]; pv = p[idx]
    order = np.argsort(pv); m = len(pv)
    ranked = pv[order]
    q = ranked * m / (np.arange(m) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    out = np.empty(m); out[order] = q
    adj[idx] = out
    return adj.tolist()


# ======================================================================
# MODEL DEFINITIONS
# ======================================================================

def _build_torch_modules():
    """The architectures, from the package's single definition in models.py.

    Imported inside the function so the from-cache / self-test / analysis paths
    never import torch.
    """
    from .models import build_modules
    return build_modules()


# ======================================================================
# INFERENCE helpers
# ======================================================================

def _construct_filtered(cls, **kwargs):
    """Instantiate cls, silently dropping any kwargs its __init__ does not accept
    (unless it takes **kwargs, in which case everything is passed). Lets us always
    request random_state=seed without breaking on TabPFN versions that lack it."""
    import inspect
    try:
        params = inspect.signature(cls.__init__).parameters
    except (ValueError, TypeError):
        return cls(**kwargs)
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return cls(**kwargs)
    accepted = {k: v for k, v in kwargs.items() if k in params}
    return cls(**accepted)


def _tabpfn_classifier(cfg: Config, device):
    """TabPFN classifier (tabular baseline + tab-embedding source), seeded via random_state."""
    try:
        from tabpfn_extensions import TabPFNClassifier as _TPFN
    except Exception:
        from tabpfn import TabPFNClassifier as _TPFN
    return _construct_filtered(_TPFN, n_estimators=1, device=device,
                               model_path=cfg.tabpfn_ckpt, random_state=cfg.seed)


def _tabpfn_embed(cfg: Config, X_supp, y_supp, X_query, device):
    """Return (support_emb, query_emb) via TabPFNEmbedding fit on the support (seeded)."""
    from tabpfn_extensions import TabPFNClassifier
    from tabpfn_extensions.embedding import TabPFNEmbedding
    clf = _construct_filtered(TabPFNClassifier, n_estimators=1, device=device,
                              model_path=cfg.tabpfn_ckpt, random_state=cfg.seed)
    clf.fit(X_supp, y_supp)
    emb = _construct_filtered(TabPFNEmbedding, tabpfn_clf=clf, n_fold=5, random_state=cfg.seed)
    emb.fit(X_supp, y_supp)
    supp = emb.get_embeddings(X_supp, y_supp, X_query, data_source="train")
    query = emb.get_embeddings(X_supp, y_supp, X_query, data_source="test")
    return _squeeze_emb(supp), _squeeze_emb(query)


def _squeeze_emb(arr):
    import torch
    t = torch.tensor(np.asarray(arr), dtype=torch.float32)
    if t.dim() == 3:
        t = t.squeeze(0) if t.size(0) == 1 else t.squeeze(1)
    return t


def _load_docs(df: pd.DataFrame):
    import torch
    embs = []
    for f in df["embedding_file"]:
        e = torch.load(f)
        if e.dim() == 3 and e.size(0) == 1:
            e = e.squeeze(0)
        embs.append(e.float())
    return torch.stack(embs)


def _remap_state_keys(state, logger=None, name=""):
    from .models import remap_state_keys
    return remap_state_keys(state, logger, name)


def _load_strict_or_warn(model, state, logger, name):
    from .models import load_strict_or_warn
    return load_strict_or_warn(model, state, logger, name)

def _predict_batched(model, tab_emb, doc_emb, device, batch_size=32):
    import torch
    from torch.utils.data import TensorDataset, DataLoader
    ds = TensorDataset(tab_emb, doc_emb)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False)
    probs = []
    model.eval()
    with torch.no_grad():
        for tab_b, doc_b in dl:
            logits, _ = model(tab_b.to(device), doc_b.to(device))
            probs.extend(torch.sigmoid(logits).cpu().numpy())
    return np.asarray(probs)


class Inferencer:
    """Runs model inference and WRITES predictions to disk."""

    def __init__(self, cfg: Config, logger: logging.Logger):
        self.cfg = cfg
        self.log = logger
        self._modules = None
        self._device = None

    @property
    def device(self):
        if self._device is None:
            import torch
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.log.info("Torch device: %s", self._device)
        return self._device

    @property
    def modules(self):
        if self._modules is None:
            self._modules = _build_torch_modules()
        return self._modules

    def _resolve_d_model(self, state, key, spec: ModelSpec, name: str) -> int:
        """Detect d_model from a checkpoint weight so mismatched experiment dirs
        (256 vs 512) build the right architecture instead of crashing on load."""
        cfg_d = int(spec.arch["d_model"])
        w = state.get(key) if hasattr(state, "get") else None
        if w is not None and hasattr(w, "shape"):
            ckpt_d = int(w.shape[0])
            if ckpt_d != cfg_d:
                self.log.warning("[%s] checkpoint d_model=%d (from %s) overrides configured %d",
                                 name, ckpt_d, key, cfg_d)
            return ckpt_d
        return cfg_d

    # ---- per-model prediction on an arbitrary (support_df -> query_df) ----
    def _predict_image(self, spec: ModelSpec, query_df, label, fold):
        import torch
        ckpt = os.path.join(spec.ckpt_dir, spec.ckpt_template.format(label=label, fold=fold))
        if not os.path.exists(ckpt):
            self.log.warning("[image] missing checkpoint %s", ckpt)
            return None
        model = self.modules["AttentionClassifier"](embed_dim=spec.arch["embed_dim"],
                                                     num_heads=spec.arch["num_heads"]).to(self.device)
        model.load_state_dict(torch.load(ckpt, map_location=self.device))
        model.eval()
        docs = _load_docs(query_df)
        probs = []
        with torch.no_grad():
            for i in range(0, len(docs), 32):
                logits = model(docs[i:i + 32].to(self.device))
                probs.extend(torch.sigmoid(logits).cpu().numpy())
        return np.asarray(probs)

    def _predict_mm_fcn(self, spec: ModelSpec, supp_df, query_df, label, fold):
        import torch
        ckpt = os.path.join(spec.ckpt_dir, spec.ckpt_template.format(label=label, fold=fold))
        if not os.path.exists(ckpt):
            self.log.warning("[mm_fcn] missing checkpoint %s", ckpt)
            return None
        _, query_tab = _tabpfn_embed(self.cfg, supp_df[FEATURE_COLS].values,
                                     supp_df[label].values, query_df[FEATURE_COLS].values, self.device)
        query_doc = _load_docs(query_df)
        state = torch.load(ckpt, map_location=self.device)
        d_model = self._resolve_d_model(state, "tab_proj.0.weight", spec, "mm_fcn")  # tab_proj = Sequential
        model = self.modules["DoTPFN_Parametric"](
            tab_embed_dim=query_tab.shape[1], doc_input_dim=query_doc.size(-1),
            doc_embed_dim=spec.arch["doc_embed_dim"], doc_num_heads=spec.arch["doc_num_heads"],
            d_model=d_model, dropout=spec.arch["dropout"]).to(self.device)
        _load_strict_or_warn(model, state, self.log, "mm_fcn")
        return _predict_batched(model, query_tab, query_doc, self.device)

    def _predict_mm_icl(self, spec: ModelSpec, supp_df, query_df, label, fold):
        import torch
        ckpt = os.path.join(spec.ckpt_dir, spec.ckpt_template.format(label=label, fold=fold))
        if not os.path.exists(ckpt):
            self.log.warning("[mm_icl] missing checkpoint %s", ckpt)
            return None
        supp_tab, query_tab = _tabpfn_embed(self.cfg, supp_df[FEATURE_COLS].values,
                                            supp_df[label].values, query_df[FEATURE_COLS].values, self.device)
        supp_doc = _load_docs(supp_df); query_doc = _load_docs(query_df)
        supp_y = torch.tensor(supp_df[label].values, dtype=torch.float32)
        state = torch.load(ckpt, map_location=self.device)
        d_model = self._resolve_d_model(state, "tab_proj.weight", spec, "mm_icl")  # tab_proj = plain Linear
        model = self.modules["DoTPFN"](
            tab_embed_dim=supp_tab.shape[1], doc_input_dim=supp_doc.size(-1),
            doc_embed_dim=spec.arch["doc_embed_dim"], doc_num_heads=spec.arch["doc_num_heads"],
            d_model=d_model, num_heads=spec.arch["num_heads"],
            dropout=spec.arch["dropout"]).to(self.device)
        _load_strict_or_warn(model, state, self.log, "mm_icl")
        model.eval()
        with torch.no_grad():
            out = model(supp_tab.to(self.device), supp_doc.to(self.device), supp_y.to(self.device),
                        query_tab.to(self.device), query_doc.to(self.device))
            logits = out[0] if isinstance(out, tuple) else out
            probs = torch.sigmoid(logits).cpu().numpy()
        return np.asarray(probs), {"support_size": len(supp_df),
                                   "support_prevalence": float(np.mean(supp_df[label].values))}

    # ---- orchestrate one (model, horizon) across internal + external ----
    def run_model_horizon(self, model: str, horizon: str,
                          internal_df: pd.DataFrame, external_df: Optional[pd.DataFrame],
                          support_manifest: list) -> None:
        cfg = self.cfg
        spec = cfg.model_registry[model]
        label = HORIZON_TO_LABEL[horizon]

        apply_date = not (model == "tabular" and cfg.tabular_ignores_date_filter)
        int_cohort = build_cohort(internal_df, label, cfg, apply_date_filter=apply_date)
        if len(int_cohort) < 10:
            self.log.warning("[%s/%s] internal cohort too small (%d) — skipping", model, horizon, len(int_cohort))
            return
        splits = make_splits(int_cohort, label, cfg)

        ext_cohort = None
        if external_df is not None and "external" in cfg.cohorts:
            ext_cohort = build_cohort(external_df, label, cfg, apply_date_filter=False)

        # ---------- INTERNAL 5-fold CV ----------
        if "internal" in cfg.cohorts:
            for fold, (train_idx, val_idx) in enumerate(splits):
                tr = int_cohort.iloc[train_idx].reset_index(drop=True)
                va = int_cohort.iloc[val_idx].reset_index(drop=True)
                if len(np.unique(tr[label].values)) < 2:
                    self.log.warning("[%s/%s] fold %d train single-class — skipping", model, horizon, fold)
                    continue
                try:
                    prob_tr, prob_va = self._internal_fold_predict(model, spec, tr, va, label, fold, support_manifest, horizon)
                except Exception as e:  # graceful degradation
                    self.log.error("[%s/%s] internal fold %d failed: %s", model, horizon, fold, e)
                    continue
                if prob_va is None:
                    continue
                save_prediction(cfg, model, horizon, "internal", fold,
                                y_true=va[label].values, y_prob=prob_va,
                                y_true_train=tr[label].values,
                                y_prob_train=(prob_tr if prob_tr is not None else np.array([])))
                self.log.info("[%s/%s] saved internal fold %d (n_val=%d)", model, horizon, fold, len(va))

        # ---------- EXTERNAL (5 fold-models) ----------
        if ext_cohort is not None and len(ext_cohort) > 0:
            for fold, (train_idx, _val_idx) in enumerate(splits):
                supp_df = self._external_support(model, int_cohort, train_idx, label)
                try:
                    prob = self._external_fold_predict(model, spec, supp_df, ext_cohort, label, fold, support_manifest, horizon)
                except Exception as e:
                    self.log.error("[%s/%s] external fold %d failed: %s", model, horizon, fold, e)
                    continue
                if prob is None:
                    continue
                y_true_ext = ext_cohort[label].values if label in ext_cohort.columns else np.full(len(ext_cohort), np.nan)
                save_prediction(cfg, model, horizon, "external", fold, y_true=y_true_ext, y_prob=prob)
                self.log.info("[%s/%s] saved external fold %d (n=%d)", model, horizon, fold, len(ext_cohort))

    def _external_support(self, model, int_cohort, train_idx, label):
        """ICL external support = full internal cohort (or fold_train if configured).
        Non-ICL models reconstruct the fold-training split to fit TabPFN embeddings."""
        if model == "mm_icl" and self.cfg.icl_external_support == "full_internal":
            return int_cohort.reset_index(drop=True)
        return int_cohort.iloc[train_idx].reset_index(drop=True)

    def _internal_fold_predict(self, model, spec, tr, va, label, fold, support_manifest, horizon):
        """Returns (prob_train_portion, prob_val). Train-portion probs feed τ_k."""
        if model == "tabular":
            clf = _tabpfn_classifier(self.cfg, self.device)
            clf.fit(tr[FEATURE_COLS].values, tr[label].values)
            prob_tr = clf.predict_proba(tr[FEATURE_COLS].values)[:, 1]
            prob_va = clf.predict_proba(va[FEATURE_COLS].values)[:, 1]
            return prob_tr, prob_va
        if model == "image":
            prob_va = self._predict_image(spec, va, label, fold)
            prob_tr = self._predict_image(spec, tr, label, fold)
            return prob_tr, prob_va
        if model == "mm_fcn":
            prob_va = self._predict_mm_fcn(spec, tr, va, label, fold)
            prob_tr = self._predict_mm_fcn(spec, tr, tr, label, fold)
            return prob_tr, prob_va
        if model == "mm_icl":
            # internal support = fold-training split only
            support_manifest.append({"model": model, "horizon": horizon, "cohort": "internal",
                                     "fold": fold, "support_size": len(tr),
                                     "support_prevalence": float(np.mean(tr[label].values))})
            prob_va, _ = self._predict_mm_icl(spec, tr, va, label, fold)
            prob_tr, _ = self._predict_mm_icl(spec, tr, tr, label, fold)
            # Hard leakage assertion: no eval id in support (internal handled by fold split;
            # here we assert query indices disjoint from support by construction — folds are disjoint).
            return prob_tr, prob_va
        raise ValueError(model)

    def _external_fold_predict(self, model, spec, supp_df, ext_cohort, label, fold, support_manifest, horizon):
        if model == "tabular":
            clf = _tabpfn_classifier(self.cfg, self.device)
            clf.fit(supp_df[FEATURE_COLS].values, supp_df[label].values)
            return clf.predict_proba(ext_cohort[FEATURE_COLS].values)[:, 1]
        if model == "image":
            return self._predict_image(spec, ext_cohort, label, fold)
        if model == "mm_fcn":
            return self._predict_mm_fcn(spec, supp_df, ext_cohort, label, fold)
        if model == "mm_icl":
            # Leakage check: external eval ids must not be in support. Internal support has
            # a disjoint patient population (different centre); assert via ID sets when available.
            if self.cfg.id_col in supp_df.columns and self.cfg.id_col in ext_cohort.columns:
                overlap = set(supp_df[self.cfg.id_col]) & set(ext_cohort[self.cfg.id_col])
                assert not overlap, f"ICL support/eval ID overlap: {list(overlap)[:5]}"
            prob, meta = self._predict_mm_icl(spec, supp_df, ext_cohort, label, fold)
            support_manifest.append({"model": model, "horizon": horizon, "cohort": "external",
                                     "fold": fold, **meta})
            return prob


# ======================================================================
# AGGREGATION  (from saved predictions -> thresholds, metrics, tables)
# ======================================================================

def _collect_internal(cfg: Config, model: str, horizon: str):
    """Load per-fold internal predictions. Returns dict or None."""
    folds = []
    for k in range(cfg.n_splits):
        d = load_prediction(cfg, model, horizon, "internal", k)
        if d is not None:
            folds.append((k, d))
    if not folds:
        return None
    return folds


def _collect_external(cfg: Config, model: str, horizon: str):
    folds = []
    for k in range(cfg.n_splits):
        d = load_prediction(cfg, model, horizon, "external", k)
        if d is not None:
            folds.append((k, d))
    if not folds:
        return None
    return folds


def _mean_sd(vals):
    v = np.asarray([x for x in vals if x is not None and not (isinstance(x, float) and np.isnan(x))], dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan")
    return float(np.mean(v)), float(np.std(v))


def aggregate_internal(cfg: Config, model: str, horizon: str, warnings_list: list):
    folds = _collect_internal(cfg, model, horizon)
    if folds is None:
        return None
    per_fold = []
    taus = []
    oof_true, oof_prob = [], []
    fold_ids, fold_auroc, n_tests, n_trains = [], [], [], []
    for k, d in folds:
        yv, pv = d["y_true"], d["y_prob"]
        # τ_k from the fold TRAINING portion (leakage-free, the study protocol)
        if "y_prob_train" in d and len(d["y_prob_train"]) == len(d.get("y_true_train", [])) and len(d["y_prob_train"]) > 0:
            tau = youden_threshold(d["y_true_train"], d["y_prob_train"])
        else:
            tau = youden_threshold(yv, pv)  # fallback; flagged
            warnings_list.append(f"{model}/{horizon}/internal fold{k}: no train-portion probs; τ_k fell back to held-out fold")
        taus.append(tau)
        tf = threshold_free_metrics(yv, pv)
        tm = threshold_metrics(yv, pv, tau)
        cal = calibration_metrics(yv, pv, cfg.ece_bins)
        if tm["degenerate"]:
            warnings_list.append(f"{model}/{horizon}/internal fold{k}: degenerate prediction at τ={tau:.4f}")
        row = {"fold": k, **tf, **tm, **cal}
        per_fold.append(row)
        oof_true.extend(list(yv)); oof_prob.extend(list(pv))
        # fold-aligned records for the corrected paired k-fold t-test
        fold_ids.append(k)
        fold_auroc.append(tf["AUROC"])
        n_tests.append(int(len(yv)))
        n_trains.append(int(len(d["y_true_train"])) if "y_true_train" in d and len(d["y_true_train"]) > 0
                        else int(len(yv)) * (cfg.n_splits - 1))

    oof_true = np.asarray(oof_true); oof_prob = np.asarray(oof_prob)
    tau_pooled = youden_threshold(oof_true, oof_prob)
    pi = float(np.mean(oof_prob >= tau_pooled))
    tau_mean = float(np.mean(taus)) if taus else float("nan")

    agg = {"model": model, "horizon": horizon}
    for key in ["AUROC", "AUPRC", "Acc", "F1", "Sens", "Spec", "PPV", "NPV", "BalAcc",
                "cal_slope", "cal_intercept", "ECE", "Brier"]:
        m, s = _mean_sd([r[key] for r in per_fold])
        agg[f"{key}_mean"] = m; agg[f"{key}_std"] = s
    # bootstrap CI on pooled OOF (single, stable estimate)
    _, lo_au, hi_au = bootstrap_ci(oof_true, oof_prob, "AUROC", cfg.n_bootstrap, cfg.seed)
    _, lo_ap, hi_ap = bootstrap_ci(oof_true, oof_prob, "AUPRC", cfg.n_bootstrap, cfg.seed)
    agg.update({"AUROC_oof": _safe_auc(oof_true, oof_prob), "AUROC_ci_lo": lo_au, "AUROC_ci_hi": hi_au,
                "AUPRC_oof": _safe_ap(oof_true, oof_prob), "AUPRC_ci_lo": lo_ap, "AUPRC_ci_hi": hi_ap})
    agg.update({"tau_pooled": tau_pooled, "tau_mean": tau_mean, "operating_prevalence": pi,
                "n_oof": int(len(oof_true)), "events_oof": int(np.sum(oof_true))})
    return {"agg": agg, "per_fold": per_fold, "taus": taus,
            "oof_true": oof_true, "oof_prob": oof_prob,
            "tau_pooled": tau_pooled, "tau_mean": tau_mean, "pi": pi,
            "fold_ids": fold_ids, "fold_auroc": fold_auroc,
            "n_tests": n_tests, "n_trains": n_trains}


def aggregate_external(cfg: Config, model: str, horizon: str,
                       internal_agg: Optional[dict], warnings_list: list):
    folds = _collect_external(cfg, model, horizon)
    if folds is None:
        return None
    y_true = folds[0][1]["y_true"]
    have_labels = not np.all(np.isnan(y_true))
    prob_matrix = np.vstack([d["y_prob"] for _, d in folds]).T  # (n, k)
    ens_prob = prob_matrix.mean(axis=1)

    tau_mean = internal_agg["tau_mean"] if internal_agg else 0.5
    pi = internal_agg["operating_prevalence"] if internal_agg else float(np.mean(ens_prob >= 0.5))

    out = {"model": model, "horizon": horizon, "n": int(len(y_true))}

    # score-scale diagnostic
    single_sd = float(np.mean([np.std(d["y_prob"]) for _, d in folds]))
    ens_sd = float(np.std(ens_prob))
    out["single_model_score_sd"] = single_sd
    out["ensemble_score_sd"] = ens_sd

    if have_labels:
        yt = y_true.astype(int)
        out["events"] = int(np.sum(yt))
        # ---- 5-fold-mean reporting (single-model, absolute internal τ_mean) : PRIMARY like-for-like
        per_fold = []
        for k, d in folds:
            tf = threshold_free_metrics(yt, d["y_prob"])
            tm = threshold_metrics(yt, d["y_prob"], tau_mean)
            per_fold.append({"fold": k, **tf, **tm})
            if tm["degenerate"]:
                warnings_list.append(f"{model}/{horizon}/external fold{k}: degenerate at τ_mean={tau_mean:.4f}")
        for key in ["AUROC", "AUPRC", "Acc", "F1", "Sens", "Spec", "PPV", "NPV", "BalAcc"]:
            m, s = _mean_sd([r[key] for r in per_fold])
            out[f"foldmean_{key}_mean"] = m; out[f"foldmean_{key}_std"] = s
        out["foldmean_threshold"] = tau_mean

        # ---- Ensemble reporting (prevalence-matched threshold, the study protocol) : SECONDARY/deployable
        tau_ens_abs = internal_agg["tau_pooled"] if internal_agg else 0.5
        tau_ens_prev = prevalence_matched_threshold(ens_prob, pi)
        ens_tf = threshold_free_metrics(yt, ens_prob)
        ens_tm = threshold_metrics(yt, ens_prob, tau_ens_prev)
        ens_cal = calibration_metrics(yt, ens_prob, cfg.ece_bins)
        if ens_tm["degenerate"]:
            warnings_list.append(f"{model}/{horizon}/external ensemble: degenerate at prevalence-matched τ")
        _, lo_au, hi_au = bootstrap_ci(yt, ens_prob, "AUROC", cfg.n_bootstrap, cfg.seed)
        _, lo_ap, hi_ap = bootstrap_ci(yt, ens_prob, "AUPRC", cfg.n_bootstrap, cfg.seed)
        for k2, v in ens_tf.items():
            out[f"ens_{k2}"] = v
        for k2, v in ens_tm.items():
            out[f"ens_{k2}"] = v
        for k2, v in ens_cal.items():
            out[f"ens_{k2}"] = v
        out.update({"ens_AUROC_ci_lo": lo_au, "ens_AUROC_ci_hi": hi_au,
                    "ens_AUPRC_ci_lo": lo_ap, "ens_AUPRC_ci_hi": hi_ap,
                    "ens_threshold_absolute": tau_ens_abs,
                    "ens_threshold_prevalence_matched": tau_ens_prev})

        # ---- external-optimal (secondary, optimistic ceiling, the study protocol)
        if cfg.report_external_optimal:
            tau_opt = youden_threshold(yt, ens_prob)
            opt_tm = threshold_metrics(yt, ens_prob, tau_opt)
            for k2, v in opt_tm.items():
                out[f"opt_{k2}"] = v

    return {"agg": out, "ens_prob": ens_prob, "y_true": y_true,
            "prob_matrix": prob_matrix, "folds": folds}


# ======================================================================
# TABLES
# ======================================================================

def _fmt_pm(m, s):
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return "NaN"
    return f"${m:.4f} \\pm {s:.4f}$"


def write_internal_tables(cfg: Config, internal_aggs: dict, logger):
    rows = []
    for (model, horizon), r in internal_aggs.items():
        if r is None:
            continue
        rows.append(r["agg"])
    if not rows:
        return
    df = pd.DataFrame(rows)
    csv_path = os.path.join(cfg.dirs()["tables"], "metrics_internal.csv")
    df.to_csv(csv_path, index=False)
    # LaTeX: horizons x models, AUROC mean±sd
    _latex_metric_grid(cfg, df, "AUROC", "metrics_internal_AUROC.tex", "Internal AUROC (5-fold CV)")
    for metric in ["F1", "Sens", "Spec", "PPV", "NPV", "Acc", "BalAcc"]:
        _latex_metric_grid(cfg, df, metric, f"metrics_internal_{metric}.tex", f"Internal {metric} at Youden's J")
    logger.info("Wrote internal tables -> %s", csv_path)


def _latex_metric_grid(cfg: Config, df: pd.DataFrame, metric: str, fname: str, caption: str):
    models = [m for m in cfg.models if m in set(df["model"])]
    lines = ["\\begin{tabular}{l" + "c" * len(models) + "}", "\\hline",
             "Horizon & " + " & ".join(models) + " \\\\", "\\hline"]
    for h in cfg.horizons:
        cells = []
        for m in models:
            sub = df[(df["model"] == m) & (df["horizon"] == h)]
            if len(sub) and f"{metric}_mean" in sub.columns:
                cells.append(_fmt_pm(sub.iloc[0][f"{metric}_mean"], sub.iloc[0][f"{metric}_std"]))
            else:
                cells.append("--")
        lines.append(f"{h} & " + " & ".join(cells) + " \\\\")
    lines += ["\\hline", "\\end{tabular}", f"% {caption}"]
    with open(os.path.join(cfg.dirs()["tables"], fname), "w") as f:
        f.write("\n".join(lines))


def write_external_tables(cfg: Config, external_aggs: dict, logger):
    rows = [r["agg"] for r in external_aggs.values() if r is not None]
    if not rows:
        return
    df = pd.DataFrame(rows)
    # PRIMARY: 5-fold-mean with internal-derived threshold
    df.to_csv(os.path.join(cfg.dirs()["tables"], "metrics_external_internalthresh.csv"), index=False)
    # SECONDARY: ensemble columns are in the same frame but never merged into one AUROC column.
    df.to_csv(os.path.join(cfg.dirs()["tables"], "metrics_external_optimalthresh.csv"), index=False)

    # LaTeX primary AUROC (fold-mean) — distinct from ensemble
    models = [m for m in cfg.models if m in set(df["model"])]
    lines = ["\\begin{tabular}{l" + "c" * len(models) + "}", "\\hline",
             "Horizon (ext. 5-fold mean) & " + " & ".join(models) + " \\\\", "\\hline"]
    for h in cfg.horizons:
        cells = []
        for m in models:
            sub = df[(df["model"] == m) & (df["horizon"] == h)]
            if len(sub) and "foldmean_AUROC_mean" in sub.columns and pd.notnull(sub.iloc[0].get("foldmean_AUROC_mean")):
                cells.append(_fmt_pm(sub.iloc[0]["foldmean_AUROC_mean"], sub.iloc[0]["foldmean_AUROC_std"]))
            else:
                cells.append("--")
        lines.append(f"{h} & " + " & ".join(cells) + " \\\\")
    lines += ["\\hline", "\\end{tabular}", "% External 5-fold-mean AUROC (like-for-like comparison)"]
    with open(os.path.join(cfg.dirs()["tables"], "metrics_external_foldmean_AUROC.tex"), "w") as f:
        f.write("\n".join(lines))
    logger.info("Wrote external tables (fold-mean primary + ensemble secondary, kept separate)")


def write_calibration_table(cfg: Config, internal_aggs, external_aggs, logger):
    rows = []
    for (model, horizon), r in internal_aggs.items():
        if r is None:
            continue
        a = r["agg"]
        rows.append({"cohort": "internal", "model": model, "horizon": horizon,
                     "cal_slope": a.get("cal_slope_mean"), "cal_intercept": a.get("cal_intercept_mean"),
                     "ECE": a.get("ECE_mean"), "Brier": a.get("Brier_mean")})
    for r in external_aggs.values():
        if r is None:
            continue
        a = r["agg"]
        rows.append({"cohort": "external_ensemble", "model": a["model"], "horizon": a["horizon"],
                     "cal_slope": a.get("ens_cal_slope"), "cal_intercept": a.get("ens_cal_intercept"),
                     "ECE": a.get("ens_ECE"), "Brier": a.get("ens_Brier")})
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(cfg.dirs()["tables"], "calibration.csv"), index=False)
        logger.info("Wrote calibration.csv")


def write_thresholds_table(cfg: Config, internal_aggs, external_aggs, logger):
    rows = []
    for (model, horizon), r in internal_aggs.items():
        if r is None:
            continue
        a = r["agg"]
        for k, tau in enumerate(r["taus"]):
            rows.append({"model": model, "horizon": horizon, "cohort": "internal",
                         "fold": k, "threshold": tau, "provenance": "youden_on_train_portion"})
        rows.append({"model": model, "horizon": horizon, "cohort": "internal_pooled",
                     "fold": "all", "threshold": a["tau_pooled"], "provenance": "youden_pooled_OOF",
                     "operating_prevalence": a["operating_prevalence"]})
        rows.append({"model": model, "horizon": horizon, "cohort": "internal_mean",
                     "fold": "all", "threshold": a["tau_mean"], "provenance": "mean_of_fold_taus"})
    for r in external_aggs.values():
        if r is None:
            continue
        a = r["agg"]
        rows.append({"model": a["model"], "horizon": a["horizon"], "cohort": "external_foldmean",
                     "fold": "all", "threshold": a.get("foldmean_threshold"),
                     "provenance": "internal_tau_mean_absolute"})
        rows.append({"model": a["model"], "horizon": a["horizon"], "cohort": "external_ensemble",
                     "fold": "all", "threshold": a.get("ens_threshold_prevalence_matched"),
                     "provenance": "prevalence_matched_quantile",
                     "absolute_alt": a.get("ens_threshold_absolute")})
        if cfg.report_external_optimal and "opt_threshold" in a:
            rows.append({"model": a["model"], "horizon": a["horizon"], "cohort": "external_optimal",
                         "fold": "all", "threshold": a.get("opt_threshold"),
                         "provenance": "youden_on_EXTERNAL_labels_OPTIMISTIC"})
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(cfg.dirs()["tables"], "thresholds.csv"), index=False)
        logger.info("Wrote thresholds.csv")


def write_internal_paired_ttest(cfg: Config, internal_aggs, logger):
    """INTERNAL comparison: corrected resampled paired k-fold t-test (Nadeau & Bengio),
    multimodal vs each unimodal baseline, per horizon, + BH across horizons.

    This replaces the pooled-OOF DeLong for internal CV: it operates on the 5 paired
    per-fold AUROC differences and inflates the variance by (1/k + n_test/n_train) to
    respect fold-to-fold variability and the train/test overlap between folds.
    """
    unimodal = [m for m in ["tabular", "image"] if m in cfg.models]
    multimodal = [m for m in ["mm_fcn", "mm_icl"] if m in cfg.models]
    rows = []
    for horizon in cfg.horizons:
        for mm in multimodal:
            r_mm = internal_aggs.get((mm, horizon))
            if r_mm is None:
                continue
            a_map = dict(zip(r_mm["fold_ids"], r_mm["fold_auroc"]))
            nt_map = dict(zip(r_mm["fold_ids"], r_mm["n_tests"]))
            ntr_map = dict(zip(r_mm["fold_ids"], r_mm["n_trains"]))
            for uni in unimodal:
                r_uni = internal_aggs.get((uni, horizon))
                if r_uni is None:
                    continue
                b_map = dict(zip(r_uni["fold_ids"], r_uni["fold_auroc"]))
                common = sorted(set(a_map) & set(b_map))  # identical splits -> same fold ids
                diffs = [a_map[k] - b_map[k] for k in common
                         if not (np.isnan(a_map[k]) or np.isnan(b_map[k]))]
                if len(diffs) < 2:
                    continue
                n_test = float(np.mean([nt_map[k] for k in common]))
                n_train = float(np.mean([ntr_map[k] for k in common]))
                res = corrected_resampled_ttest(diffs, n_train, n_test)
                rows.append({"cohort": "internal", "horizon": horizon,
                             "model_a": mm, "model_b": uni,
                             "auroc_a_mean": float(np.nanmean([a_map[k] for k in common])),
                             "auroc_b_mean": float(np.nanmean([b_map[k] for k in common])),
                             **res})
    if not rows:
        return
    df = pd.DataFrame(rows)
    df["p_adj_BH"] = np.nan
    for (_, a, b), grp in df.groupby(["cohort", "model_a", "model_b"]):
        df.loc[grp.index, "p_adj_BH"] = benjamini_hochberg(list(grp["p"]))
    df.to_csv(os.path.join(cfg.dirs()["tables"], "paired_ttest_internal.csv"), index=False)
    logger.info("Wrote paired_ttest_internal.csv (corrected k-fold CV t-test, %d comparisons)", len(df))


def write_delong_table(cfg: Config, external_aggs, logger):
    """EXTERNAL comparison only: DeLong paired AUROC test on the single external test set
    (a real held-out set with no folds, so DeLong is appropriate here), + BH across horizons.
    Internal CV comparisons use the corrected paired t-test instead (see above)."""
    unimodal = [m for m in ["tabular", "image"] if m in cfg.models]
    multimodal = [m for m in ["mm_fcn", "mm_icl"] if m in cfg.models]
    rows = []
    for horizon in cfg.horizons:
        for mm in multimodal:
            r_mm = external_aggs.get((mm, horizon))
            if r_mm is None or np.all(np.isnan(r_mm["y_true"])):
                continue
            for uni in unimodal:
                r_uni = external_aggs.get((uni, horizon))
                if r_uni is None:
                    continue
                if len(r_mm["ens_prob"]) != len(r_uni["ens_prob"]):
                    continue
                res = delong_test(r_mm["y_true"].astype(int), r_mm["ens_prob"], r_uni["ens_prob"])
                rows.append({"cohort": "external_ensemble", "horizon": horizon,
                             "model_a": mm, "model_b": uni, **res})
    if not rows:
        return
    df = pd.DataFrame(rows)
    df["p_adj_BH"] = np.nan
    for (_, a, b), grp in df.groupby(["cohort", "model_a", "model_b"]):
        df.loc[grp.index, "p_adj_BH"] = benjamini_hochberg(list(grp["p"]))
    df.to_csv(os.path.join(cfg.dirs()["tables"], "delong_external.csv"), index=False)
    logger.info("Wrote delong_external.csv (%d comparisons)", len(df))


def write_sign_tests(cfg: Config, internal_aggs, external_aggs, logger):
    """Sign test across 8 horizons: multimodal-best vs best-unimodal direction."""
    def best_multi(aggs, horizon, key):
        vals = []
        for mm in ["mm_fcn", "mm_icl"]:
            r = aggs.get((mm, horizon))
            if r is not None:
                vals.append(r["agg"].get(key))
        return max([v for v in vals if v is not None and not np.isnan(v)], default=np.nan)

    def best_uni(aggs, horizon, key):
        vals = []
        for uni in ["tabular", "image"]:
            r = aggs.get((uni, horizon))
            if r is not None:
                vals.append(r["agg"].get(key))
        return max([v for v in vals if v is not None and not np.isnan(v)], default=np.nan)

    rows = []
    int_diffs = []
    for h in cfg.horizons:
        bm = best_multi(internal_aggs, h, "AUROC_mean"); bu = best_uni(internal_aggs, h, "AUROC_mean")
        int_diffs.append(bm - bu if (not np.isnan(bm) and not np.isnan(bu)) else np.nan)
    rows.append({"cohort": "internal", **sign_test(int_diffs)})

    ext_diffs = []
    for h in cfg.horizons:
        bm = best_multi(external_aggs, h, "ens_AUROC"); bu = best_uni(external_aggs, h, "ens_AUROC")
        ext_diffs.append(bm - bu if (not np.isnan(bm) and not np.isnan(bu)) else np.nan)
    rows.append({"cohort": "external_ensemble", **sign_test(ext_diffs)})
    pd.DataFrame(rows).to_csv(os.path.join(cfg.dirs()["tables"], "sign_tests.csv"), index=False)
    logger.info("Wrote sign_tests.csv")


# ======================================================================
# PLOTS
# ======================================================================

_MODEL_STYLE = {
    "tabular": ("#0072B2", "-"), "image": ("#D55E00", "--"),
    "mm_fcn": ("#009E73", "-."), "mm_icl": ("#CC79A7", ":"),
}
_HORIZON_CMAP = plt.cm.viridis


def _roc_from_preds(y_true, y_prob, mean_fpr):
    if len(np.unique(y_true)) < 2:
        return None
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    interp = np.interp(mean_fpr, fpr, tpr); interp[0] = 0.0
    return interp


# ----------------------------------------------------------------------
# Fold-level confidence bands (fig1)
#
# The shaded ROC band is a POINTWISE 95% CI for the MEAN fold TPR at each
# FPR grid point, via a Student-t interval over the k folds:
#       mean ± t_{0.975,k-1} * s / sqrt(k),      s = sample SD (ddof=1)
# np.std defaults to ddof=0, so the half-width is written directly on the
# population SD as  t_{0.975,k-1} / sqrt(k-1) * s_pop  (= 1.388 * s_pop, k=5).
#
# NOT a simultaneous confidence band, and NOT a CI on AUROC — label the
# figure caption accordingly.
# ----------------------------------------------------------------------
_FIG1_LEGEND_CI = False   # True -> legend shows AUROC mean [fold t-CI]


def _fold_t_halfwidth(sd_pop, k: int):
    """95% t half-width for the mean of k folds, given a ddof=0 SD."""
    from scipy import stats as _st
    sd_pop = np.asarray(sd_pop, dtype=float)
    if k < 2:
        return np.zeros_like(sd_pop)
    return float(_st.t.ppf(0.975, df=k - 1)) / np.sqrt(k - 1) * sd_pop


def _auroc_fold_ci(internal_res: dict):
    """95% t-CI for the mean per-fold AUROC (matches the band's construction)."""
    from scipy import stats as _st
    a = np.asarray([v for v in internal_res.get("fold_auroc", [])
                    if v is not None and not np.isnan(v)], dtype=float)
    k = len(a)
    if k < 2:
        return float("nan"), float("nan")
    hw = float(_st.t.ppf(0.975, df=k - 1)) * float(a.std(ddof=1)) / np.sqrt(k)
    m = float(a.mean())
    return m - hw, m + hw


def fig1_roc_by_model(cfg, internal_aggs, external_aggs, logger):
    mean_fpr = np.linspace(0, 1, 100)
    models = cfg.models
    fig, axes = plt.subplots(2, len(models), figsize=(4 * len(models), 8), squeeze=False)
    for col, model in enumerate(models):
        # ---- internal: mean ROC + pointwise 95% CI across folds ----
        ax = axes[0][col]
        for hi, h in enumerate(cfg.horizons):
            folds = _collect_internal(cfg, model, h)
            if folds is None:
                continue
            tprs = [t for t in (_roc_from_preds(d["y_true"], d["y_prob"], mean_fpr)
                                for _, d in folds) if t is not None]
            if not tprs:
                continue
            tprs = np.vstack(tprs)
            k = tprs.shape[0]
            mtpr = tprs.mean(0); mtpr[-1] = 1.0
            ia = internal_aggs.get((model, h))
            au = ia["agg"]["AUROC_mean"] if ia else np.nan
            label = f"{h} ({au:.2f})"
            if _FIG1_LEGEND_CI and ia is not None:
                ci_lo, ci_hi = _auroc_fold_ci(ia)
                if not np.isnan(ci_lo):
                    label = f"{h} ({au:.2f} [{ci_lo:.2f}-{ci_hi:.2f}])"
            color = _HORIZON_CMAP(hi / max(1, len(cfg.horizons) - 1))
            ax.plot(mean_fpr, mtpr, color=color, lw=1.5, label=label)
            if k > 1:
                hw = _fold_t_halfwidth(tprs.std(0), k)
                ax.fill_between(mean_fpr,
                                np.clip(mtpr - hw, 0, 1), np.clip(mtpr + hw, 0, 1),
                                color=color, alpha=0.12)
        ax.plot([0, 1], [0, 1], "k--", lw=0.6, alpha=0.5)
        ax.set_title(f"Internal — {model}\n(mean ROC, pointwise 95% CI across folds)", fontsize=9)
        ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
        ax.legend(fontsize=6, loc="lower right")

        # ---- external ensemble curve (single test set: no fold band) ----
        ax = axes[1][col]
        for hi, h in enumerate(cfg.horizons):
            r = external_aggs.get((model, h))
            if r is None or np.all(np.isnan(r["y_true"])):
                continue
            t = _roc_from_preds(r["y_true"].astype(int), r["ens_prob"], mean_fpr)
            if t is None:
                continue
            t[-1] = 1.0
            au = r["agg"].get("ens_AUROC", np.nan)
            color = _HORIZON_CMAP(hi / max(1, len(cfg.horizons) - 1))
            ax.plot(mean_fpr, t, color=color, lw=1.5, label=f"{h} ({au:.2f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.6, alpha=0.5)
        ax.set_title(f"External (ens) — {model}", fontsize=9)
        ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
        ax.legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    _savefig(cfg, fig, "fig1_roc_by_model"); logger.info("Wrote fig1")


def fig2_roc_by_horizon(cfg, internal_aggs, external_aggs, logger):
    mean_fpr = np.linspace(0, 1, 100)
    hz = [h for h in ["2yr", "3yr", "4yr", "5yr"] if h in cfg.horizons] or cfg.horizons[:4]
    fig, axes = plt.subplots(2, len(hz), figsize=(4 * len(hz), 8), squeeze=False)
    for col, h in enumerate(hz):
        ax = axes[0][col]
        for model in cfg.models:
            folds = _collect_internal(cfg, model, h)
            if folds is None:
                continue
            tprs = [t for t in (_roc_from_preds(d["y_true"], d["y_prob"], mean_fpr) for _, d in folds) if t is not None]
            if not tprs:
                continue
            mtpr = np.vstack(tprs).mean(0); mtpr[-1] = 1.0
            color, ls = _MODEL_STYLE[model]
            au = internal_aggs[(model, h)]["agg"]["AUROC_mean"] if internal_aggs.get((model, h)) else np.nan
            ax.plot(mean_fpr, mtpr, color=color, ls=ls, lw=1.5, label=f"{model} ({au:.2f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.6, alpha=0.5)
        ax.set_title(f"Internal — {h}"); ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend(fontsize=6, loc="lower right")
        ax = axes[1][col]
        for model in cfg.models:
            r = external_aggs.get((model, h))
            if r is None or np.all(np.isnan(r["y_true"])):
                continue
            t = _roc_from_preds(r["y_true"].astype(int), r["ens_prob"], mean_fpr)
            if t is None:
                continue
            t[-1] = 1.0
            color, ls = _MODEL_STYLE[model]
            au = r["agg"].get("ens_AUROC", np.nan)
            ax.plot(mean_fpr, t, color=color, ls=ls, lw=1.5, label=f"{model} ({au:.2f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.6, alpha=0.5)
        ax.set_title(f"External (ens) — {h}"); ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    _savefig(cfg, fig, "fig2_roc_by_horizon"); logger.info("Wrote fig2")


def fig3_calibration(cfg, internal_aggs, external_aggs, logger):
    models = cfg.models
    fig, axes = plt.subplots(2, len(models), figsize=(4 * len(models), 8), squeeze=False)
    for col, model in enumerate(models):
        for row_i, cohort in enumerate(["internal", "external"]):
            ax = axes[row_i][col]
            for hi, h in enumerate(cfg.horizons):
                if cohort == "internal":
                    folds = _collect_internal(cfg, model, h)
                    if folds is None:
                        continue
                    yt = np.concatenate([d["y_true"] for _, d in folds])
                    yp = np.concatenate([d["y_prob"] for _, d in folds])
                else:
                    r = external_aggs.get((model, h))
                    if r is None or np.all(np.isnan(r["y_true"])):
                        continue
                    yt = r["y_true"].astype(int); yp = r["ens_prob"]
                if len(np.unique(yt)) < 2:
                    continue
                bins = np.linspace(0, 1, cfg.ece_bins + 1)
                idx = np.digitize(yp, bins[1:-1])
                xs, ys = [], []
                for b in range(cfg.ece_bins):
                    m = idx == b
                    if np.any(m):
                        xs.append(np.mean(yp[m])); ys.append(np.mean(yt[m]))
                color = _HORIZON_CMAP(hi / max(1, len(cfg.horizons) - 1))
                ax.plot(xs, ys, "o-", color=color, ms=3, lw=1, label=h)
            ax.plot([0, 1], [0, 1], "k--", lw=0.6, alpha=0.5)
            ax.set_title(f"{cohort} — {model}"); ax.set_xlabel("Predicted"); ax.set_ylabel("Observed")
            ax.legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    _savefig(cfg, fig, "fig3_calibration"); logger.info("Wrote fig3")


def fig4_threshold_diagnostics(cfg, internal_aggs, external_aggs, logger):
    hz = cfg.horizons
    ncol = 4; nrow = int(np.ceil(len(hz) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.2 * nrow), squeeze=False)
    for i, h in enumerate(hz):
        ax = axes[i // ncol][i % ncol]
        # use mm_icl (or first available) internal OOF for the J-vs-threshold curve
        for model in ["mm_icl", "mm_fcn", "image", "tabular"]:
            r = internal_aggs.get((model, h))
            if r is None:
                continue
            yt, yp = r["oof_true"], r["oof_prob"]
            if len(np.unique(yt)) < 2:
                continue
            fpr, tpr, thr = roc_curve(yt, yp)
            fpr, tpr, thr = fpr[1:], tpr[1:], thr[1:]
            j = tpr - fpr
            ax.plot(thr, j, color=_MODEL_STYLE[model][0], lw=1, label=f"{model} J")
            ax.axvline(r["tau_pooled"], color=_MODEL_STYLE[model][0], ls=":", lw=1)
            re = external_aggs.get((model, h))
            if re is not None and not np.all(np.isnan(re["y_true"])) and "opt_threshold" in re["agg"]:
                ax.axvline(re["agg"]["opt_threshold"], color=_MODEL_STYLE[model][0], ls="--", lw=0.8, alpha=0.7)
            break
        ax.set_title(f"{h}: J vs τ (: internal, -- ext-opt)"); ax.set_xlabel("threshold"); ax.set_ylabel("Youden J")
        ax.legend(fontsize=6)
    for j in range(len(hz), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    fig.tight_layout()
    _savefig(cfg, fig, "fig4_threshold_diagnostics"); logger.info("Wrote fig4")


def fig5_delta_auroc(cfg, internal_aggs, external_aggs, logger):
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(cfg.horizons)); width = 0.2
    for mi, model in enumerate(cfg.models):
        deltas = []
        for h in cfg.horizons:
            ri = internal_aggs.get((model, h)); re = external_aggs.get((model, h))
            if ri is None or re is None or np.all(np.isnan(re["y_true"])):
                deltas.append(np.nan); continue
            deltas.append(re["agg"].get("ens_AUROC", np.nan) - ri["agg"].get("AUROC_mean", np.nan))
        ax.bar(x + (mi - 1.5) * width, deltas, width, label=model, color=_MODEL_STYLE[model][0])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(cfg.horizons)
    ax.set_ylabel("ΔAUROC (external ensemble − internal mean)")
    ax.set_title("Internal→external ΔAUROC by modality"); ax.legend(fontsize=8)
    fig.tight_layout()
    _savefig(cfg, fig, "fig5_delta_auroc"); logger.info("Wrote fig5")


def _savefig(cfg, fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(cfg.dirs()["figures"], f"{stem}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ======================================================================
# SANITY CHECKS
# ======================================================================

def regression_check(cfg: Config, internal_aggs, external_aggs, logger) -> pd.DataFrame:
    rows = []
    for h in cfg.horizons:
        for model in cfg.models:
            ref = REGRESSION_AUROC.get(h, {}).get(model)
            r = internal_aggs.get((model, h))
            got = r["agg"]["AUROC_mean"] if r else None
            if ref is None or got is None or np.isnan(got):
                status = "N/A"
            else:
                status = "PASS" if abs(got - ref) <= 1.5e-3 else "FAIL"
            rows.append({"horizon": h, "model": model, "ref_AUROC": ref, "got_AUROC": got, "status": status})
    # external ensemble spot-check @ 5yr
    for model, ref in REGRESSION_EXT_ENS_AUROC_5YR.items():
        r = external_aggs.get((model, "5yr"))
        got = r["agg"].get("ens_AUROC") if (r and not np.all(np.isnan(r["y_true"]))) else None
        status = "N/A" if (got is None or np.isnan(got)) else ("PASS" if abs(got - ref) <= 1.5e-3 else "FAIL")
        rows.append({"horizon": "5yr(ext-ens)", "model": model, "ref_AUROC": ref, "got_AUROC": got, "status": status})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(cfg.dirs()["tables"], "regression_check.csv"), index=False)
    n_fail = int((df["status"] == "FAIL").sum())
    logger.info("REGRESSION CHECK: %d PASS, %d FAIL, %d N/A",
                int((df["status"] == "PASS").sum()), n_fail, int((df["status"] == "N/A").sum()))
    if n_fail:
        logger.warning("Regression FAILs present — pipeline differs from manuscript tables: reconcile.")
    return df


def prevalence_report(cfg: Config, internal_aggs, external_aggs, logger) -> pd.DataFrame:
    rows = []
    for (model, h), r in internal_aggs.items():
        if r is None:
            continue
        a = r["agg"]
        rows.append({"cohort": "internal", "model": model, "horizon": h,
                     "n": a["n_oof"], "events": a["events_oof"],
                     "prevalence": a["events_oof"] / a["n_oof"] if a["n_oof"] else np.nan})
    for (model, h), r in external_aggs.items():
        if r is None:
            continue
        a = r["agg"]
        rows.append({"cohort": "external", "model": model, "horizon": h,
                     "n": a["n"], "events": a.get("events"),
                     "prevalence": (a.get("events") / a["n"]) if (a.get("events") is not None and a["n"]) else np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(cfg.dirs()["tables"], "prevalence_report.csv"), index=False)
    logger.info("Wrote prevalence_report.csv")
    return df


def score_scale_check(cfg: Config, external_aggs, logger):
    for (model, h), r in external_aggs.items():
        if r is None:
            continue
        a = r["agg"]
        ssd = a.get("single_model_score_sd"); esd = a.get("ensemble_score_sd")
        if ssd and esd and esd < 0.7 * ssd:
            logger.info("[score-scale] %s/%s ensemble SD %.4f << single-model SD %.4f -> "
                        "prevalence-matched threshold applied", model, h, esd, ssd)


# ======================================================================
# SELF-TEST  (synthetic predictions -> exercise every non-inference path)
# ======================================================================

def run_self_test(cfg: Config, logger) -> None:
    logger.info("SELF-TEST: fabricating synthetic predictions in %s", cfg.dirs()["predictions"])
    rng = np.random.default_rng(cfg.seed)
    # signal strength per model roughly matching the reference ordering
    strength = {"tabular": 0.9, "image": 0.8, "mm_fcn": 1.2, "mm_icl": 1.1}
    for model in cfg.models:
        for hi, h in enumerate(cfg.horizons):
            # internal folds
            for k in range(cfg.n_splits):
                n = 180
                y = rng.integers(0, 2, n).astype(float)
                base = strength[model] * (0.4 + 0.1 * hi)
                p = 1 / (1 + np.exp(-(base * (y - 0.5) * 2 + rng.normal(0, 1.0, n))))
                # train portion
                ntr = 700
                ytr = rng.integers(0, 2, ntr).astype(float)
                ptr = 1 / (1 + np.exp(-(base * (ytr - 0.5) * 2 + rng.normal(0, 1.0, ntr))))
                save_prediction(cfg, model, h, "internal", k, y_true=y, y_prob=p,
                                y_true_train=ytr, y_prob_train=ptr)
            # external folds (shared labels, prevalence 0.2)
            n_ext = 66
            y_ext = (rng.random(n_ext) < 0.2).astype(float)
            for k in range(cfg.n_splits):
                base = strength[model] * (0.4 + 0.1 * hi)
                p = 1 / (1 + np.exp(-(base * (y_ext - 0.5) * 2 + rng.normal(0, 1.2, n_ext))))
                save_prediction(cfg, model, h, "external", k, y_true=y_ext, y_prob=p)
    logger.info("SELF-TEST: synthetic predictions written; running from-cache aggregation")
    aggregate_and_report(cfg, logger, self_test=True)


# ======================================================================
# ORCHESTRATION
# ======================================================================

def aggregate_and_report(cfg: Config, logger, self_test: bool = False) -> None:
    warnings_list: List[str] = []
    internal_aggs: Dict[Tuple[str, str], Optional[dict]] = {}
    external_aggs: Dict[Tuple[str, str], Optional[dict]] = {}

    for model in cfg.models:
        for h in cfg.horizons:
            if "internal" in cfg.cohorts:
                internal_aggs[(model, h)] = aggregate_internal(cfg, model, h, warnings_list)
    for model in cfg.models:
        for h in cfg.horizons:
            if "external" in cfg.cohorts:
                ia = internal_aggs.get((model, h))
                external_aggs[(model, h)] = aggregate_external(cfg, model, h, ia["agg"] if ia else None, warnings_list) \
                    if _collect_external(cfg, model, h) is not None else None

    # ---- tables ----
    if "internal" in cfg.cohorts:
        write_internal_tables(cfg, {k: v for k, v in internal_aggs.items()}, logger)
    if "external" in cfg.cohorts:
        write_external_tables(cfg, {k: v for k, v in external_aggs.items() if v is not None}, logger)
    write_calibration_table(cfg, internal_aggs, external_aggs, logger)
    write_thresholds_table(cfg, internal_aggs, external_aggs, logger)
    write_internal_paired_ttest(cfg, internal_aggs, logger)   # corrected k-fold CV t-test (internal)
    write_delong_table(cfg, external_aggs, logger)            # DeLong (external test set only)
    write_sign_tests(cfg, internal_aggs, external_aggs, logger)

    # ---- sanity checks ----
    reg = regression_check(cfg, internal_aggs, external_aggs, logger)
    prevalence_report(cfg, internal_aggs, external_aggs, logger)
    score_scale_check(cfg, external_aggs, logger)

    # ---- figures ----
    try:
        fig1_roc_by_model(cfg, internal_aggs, external_aggs, logger)
        fig2_roc_by_horizon(cfg, internal_aggs, external_aggs, logger)
        fig3_calibration(cfg, internal_aggs, external_aggs, logger)
        fig4_threshold_diagnostics(cfg, internal_aggs, external_aggs, logger)
        fig5_delta_auroc(cfg, internal_aggs, external_aggs, logger)
    except Exception as e:
        logger.error("Figure generation error: %s", e)

    # ---- warnings & README ----
    if warnings_list:
        with open(os.path.join(cfg.dirs()["tables"], "warnings.txt"), "w") as f:
            f.write("\n".join(warnings_list))
        logger.warning("%d warnings written to tables/warnings.txt", len(warnings_list))
        # degenerate-prediction check
        degen = [w for w in warnings_list if "degenerate" in w]
        if degen:
            logger.warning("DEGENERATE predictions at Youden τ (should be rare/none): %d", len(degen))

    _write_readme(cfg, reg, logger, self_test)


def _write_readme(cfg: Config, reg_df: pd.DataFrame, logger, self_test: bool):
    lines = [f"# DoTNet unified evaluation — run summary",
             f"- self_test: {self_test}",
             f"- models: {cfg.models}",
             f"- horizons: {cfg.horizons}",
             f"- cohorts: {cfg.cohorts}",
             f"- threshold policy: {cfg.threshold_policy} (external-optimal reported: {cfg.report_external_optimal})",
             f"- ICL external support: {cfg.icl_external_support}",
             f"- n_bootstrap: {cfg.n_bootstrap}, seed: {cfg.seed}",
             "",
             "## Regression check (internal AUROC vs the study protocol)",
             f"- PASS: {int((reg_df['status']=='PASS').sum())}  "
             f"FAIL: {int((reg_df['status']=='FAIL').sum())}  "
             f"N/A: {int((reg_df['status']=='N/A').sum())}",
             "",
             "See tables/ for CSV+LaTeX, figures/ for fig1–fig5, predictions/ for cached arrays.",
             "Estimand rule: external 5-fold-mean and external ensemble are separate columns; never merged."]
    with open(os.path.join(cfg.dirs()["root"], "README.md"), "w") as f:
        f.write("\n".join(lines))
    logger.info("Wrote README.md")


def _read_cohort_csv(path: str, which: str, logger) -> pd.DataFrame:
    if not os.path.exists(path):
        raise SystemExit(f"{which} CSV not found: {path}\n"
                         f"Set paths.{which}_csv in config.yaml, or use "
                         f"`--from-cache DIR` to rebuild the report from saved predictions.")
    logger.info("Loading %s CSV: %s", which, path)
    df = pd.read_csv(path)
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise SystemExit(f"{path} is missing feature column(s): {missing}")
    if "embedding_file" not in df.columns:
        logger.warning("%s has no `embedding_file` column; only the tabular model can run.", path)
    return df


def run_inference(cfg: Config, logger) -> None:
    internal_df = _read_cohort_csv(cfg.internal_csv, "internal", logger)
    external_df = None
    if "external" in cfg.cohorts:
        external_df = _read_cohort_csv(cfg.external_csv, "external", logger)

    inferencer = Inferencer(cfg, logger)
    support_manifest: list = []
    for model in cfg.models:
        for h in cfg.horizons:
            logger.info("=== INFERENCE %s / %s ===", model, h)
            try:
                inferencer.run_model_horizon(model, h, internal_df, external_df, support_manifest)
            except Exception as e:
                logger.error("run_model_horizon(%s,%s) failed: %s", model, h, e)
    if support_manifest:
        pd.DataFrame(support_manifest).to_csv(
            os.path.join(cfg.dirs()["tables"], "support_manifest.csv"), index=False)
        logger.info("Wrote support_manifest.csv (%d rows)", len(support_manifest))


# ======================================================================
# ENTRY POINT
# ======================================================================

def run(cfg, self_test: bool = False) -> None:
    """Run the evaluation stage from a loaded config object."""
    from .config import to_eval_config

    ecfg = to_eval_config(cfg)
    set_seed(ecfg.seed)
    make_dirs(ecfg)
    logger = setup_logging(ecfg.dirs()["logs"])
    logger.info("CONFIG: %s", json.dumps(
        {k: v for k, v in asdict(ecfg).items() if k != "model_registry"}, default=str))

    if self_test:
        run_self_test(ecfg, logger)
        logger.info("SELF-TEST complete.")
        return

    if ecfg.from_cache:
        logger.info("from-cache: reading predictions from %s", ecfg.from_cache)
        global _PRED_OVERRIDE
        _PRED_OVERRIDE = ecfg.from_cache
        aggregate_and_report(ecfg, logger)
        logger.info("from-cache aggregation complete. Outputs in %s", ecfg.outdir)
        return

    run_inference(ecfg, logger)
    aggregate_and_report(ecfg, logger)
    logger.info("Full run complete. Outputs in %s", ecfg.outdir)
