"""
models.py
Implements the four lightweight models configured in Section 3.4 of the report:
  1. Random Forest (M=200, balanced_subsample)
  2. XGBoost (200 rounds, eta=0.08, max_depth=6, L1/L2 reg, dynamic scale_pos_weight)
  3. Isolation Forest (200 iTrees, max_samples=256, benign-only training, 1% val FPR calibration)
  4. Local Outlier Factor (novelty=True, n_neighbors=20, benign-only training, 1% val FPR calibration)

Also computes all operational evaluation metrics defined in Section 3.6:
  Precision, Recall (TPR), F1-Score (Binary & Macro), FPR, FNR, ROC-AUC, PR-AUC,
  and inference latency (ms per 1,000 queries).
"""

from __future__ import annotations

import time
from typing import Dict, Tuple

import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import LocalOutlierFactor
from xgboost import XGBClassifier

SEED = 42


def compute_security_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    infer_seconds: float,
) -> Dict[str, float]:
    """Computes full suite of threshold-dependent and threshold-independent security metrics."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1_bin = float(f1_score(y_true, y_pred, zero_division=0))
    f1_mac = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    if len(np.unique(y_true)) == 2:
        roc_auc = float(roc_auc_score(y_true, y_score))
        pr_auc = float(average_precision_score(y_true, y_score))
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")

    latency_ms_per_1k = float((infer_seconds / max(1, len(y_true))) * 1000.0 * 1000.0)

    return {
        "precision": round(prec, 4),
        "recall_tpr": round(rec, 4),
        "f1_binary": round(f1_bin, 4),
        "f1_macro": round(f1_mac, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "roc_auc": round(roc_auc, 4) if not np.isnan(roc_auc) else np.nan,
        "pr_auc": round(pr_auc, 4) if not np.isnan(pr_auc) else np.nan,
        "latency_ms_per_1k": round(latency_ms_per_1k, 4),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def calibrate_threshold_at_fpr(
    benign_val_scores: np.ndarray,
    target_fpr: float = 0.01,
) -> float:
    """
    Calibrates decision threshold so that at most `target_fpr` (default 1%) of held-out
    benign validation samples exceed the threshold (higher score = more anomalous).
    """
    return float(np.quantile(benign_val_scores, 1.0 - target_fpr))


def train_eval_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    calibrate_fpr: float | None = None,
    seed: int = SEED,
) -> Tuple[RandomForestClassifier, Dict[str, float], np.ndarray, np.ndarray]:
    clf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )
    clf.fit(X_train, y_train)

    t0 = time.perf_counter()
    y_score = clf.predict_proba(X_test)[:, 1]
    infer_s = time.perf_counter() - t0

    if calibrate_fpr is not None:
        val_ben = X_val[y_val == 0]
        val_scores = clf.predict_proba(val_ben)[:, 1]
        thr = calibrate_threshold_at_fpr(val_scores, target_fpr=calibrate_fpr)
        y_pred = (y_score > thr).astype(np.int8)
    else:
        y_pred = (y_score >= 0.5).astype(np.int8)

    metrics = compute_security_metrics(y_test, y_pred, y_score, infer_s)
    return clf, metrics, y_pred, y_score


def train_eval_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    calibrate_fpr: float | None = None,
    seed: int = SEED,
) -> Tuple[XGBClassifier, Dict[str, float], np.ndarray, np.ndarray]:
    n_neg = int(np.sum(y_train == 0))
    n_pos = int(np.sum(y_train == 1))
    spw = float(n_neg / max(1, n_pos))

    clf = XGBClassifier(
        n_estimators=200,
        learning_rate=0.08,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=spw,
        reg_alpha=0.1,
        reg_lambda=1.0,
        tree_method="hist",
        eval_metric="logloss",
        n_jobs=-1,
        random_state=seed,
    )
    clf.fit(X_train, y_train)

    t0 = time.perf_counter()
    y_score = clf.predict_proba(X_test)[:, 1]
    infer_s = time.perf_counter() - t0

    if calibrate_fpr is not None:
        val_ben = X_val[y_val == 0]
        val_scores = clf.predict_proba(val_ben)[:, 1]
        thr = calibrate_threshold_at_fpr(val_scores, target_fpr=calibrate_fpr)
        y_pred = (y_score > thr).astype(np.int8)
    else:
        y_pred = (y_score >= 0.5).astype(np.int8)

    metrics = compute_security_metrics(y_test, y_pred, y_score, infer_s)
    return clf, metrics, y_pred, y_score


def train_eval_isolation_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    target_fpr: float = 0.01,
    seed: int = SEED,
) -> Tuple[IsolationForest, Dict[str, float], np.ndarray, np.ndarray]:
    """Trained strictly on benign inliers (y_train == 0), calibrated at target_fpr on benign val."""
    X_ben_tr = X_train[y_train == 0]
    X_ben_va = X_val[y_val == 0]

    clf = IsolationForest(
        n_estimators=200,
        max_samples=256,
        n_jobs=-1,
        random_state=seed,
    )
    clf.fit(X_ben_tr)

    # Negate score_samples so higher score == more anomalous
    val_scores = -clf.score_samples(X_ben_va)
    thr = calibrate_threshold_at_fpr(val_scores, target_fpr=target_fpr)

    t0 = time.perf_counter()
    y_score = -clf.score_samples(X_test)
    infer_s = time.perf_counter() - t0
    y_pred = (y_score > thr).astype(np.int8)

    metrics = compute_security_metrics(y_test, y_pred, y_score, infer_s)
    return clf, metrics, y_pred, y_score


def train_eval_lof(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    target_fpr: float = 0.01,
    max_benign_fit: int = 25000,
    seed: int = SEED,
) -> Tuple[LocalOutlierFactor, Dict[str, float], np.ndarray, np.ndarray]:
    """
    Trained strictly on benign inliers (novelty=True, k=20).
    Caps benign fit sample size to `max_benign_fit` via deterministic subsampling so kNN stays fast on CPU.
    """
    X_ben_tr = X_train[y_train == 0]
    X_ben_va = X_val[y_val == 0]
    if len(X_ben_tr) > max_benign_fit:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X_ben_tr), size=max_benign_fit, replace=False)
        X_ben_tr = X_ben_tr[idx]

    clf = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=-1)
    clf.fit(X_ben_tr)

    val_scores = -clf.score_samples(X_ben_va)
    thr = calibrate_threshold_at_fpr(val_scores, target_fpr=target_fpr)

    t0 = time.perf_counter()
    y_score = -clf.score_samples(X_test)
    infer_s = time.perf_counter() - t0
    y_pred = (y_score > thr).astype(np.int8)

    metrics = compute_security_metrics(y_test, y_pred, y_score, infer_s)
    return clf, metrics, y_pred, y_score
