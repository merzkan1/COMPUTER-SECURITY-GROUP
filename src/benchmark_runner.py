"""
benchmark_runner.py
Main CLI orchestrator for Person 2's experiments:
  - Exp-1 (C1): Temporal Leakage Quantification on EXF-2021 (Random vs. Chronological + Purge)
  - Exp-2 (C3): Low-and-Slow Stealth Sensitivity (Heavy vs. Light & 6 payload categories)
  - Exp-3 (C2): Cross-Tool Generalization via LOTO (Unified 15-feature dataset)
  - Exp-4 (C4): Supervised (RF, XGBoost) vs. Unsupervised (iForest, LOF) at 1% FPR on LOTO

Usage examples:
  # Run real Exp-1 and Exp-2 today on CIC-Bell-DNS-EXF-2021:
  python hw5/src/benchmark_runner.py --exp 1 2

  # Run Exp-3 and Exp-4 on Person 1's real unified_loto_15f.parquet (or mock file):
  python hw5/src/benchmark_runner.py --exp 3 4 --loto-data hw5/data_processed/unified_loto_15f.parquet
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

import numpy as np
import pandas as pd

# Allow running directly as `python hw5/src/benchmark_runner.py`
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from exf2021_loader import (
    STATEFUL_FEATURE_COLS,
    STATELESS_FEATURE_COLS,
    UNIFIED_15_FEATURE_COLS,
    load_exf2021_stateful,
    load_exf2021_stateless,
    load_unified_loto_dataset,
)
from leakage_splitters import (
    capture_isolated_chronological_split,
    exp2_heavy_vs_light_split,
    fit_transform_train_only,
    iter_loto_folds,
    random_stratified_split,
    within_capture_chronological_purge_split,
)
from models import (
    compute_security_metrics,
    train_eval_isolation_forest,
    train_eval_lof,
    train_eval_random_forest,
    train_eval_xgboost,
)


def compute_stateful_autocorrelation(df_sf: pd.DataFrame) -> pd.DataFrame:
    """Computes lag-1 and lag-5 autocorrelation across stateful EXF-2021 captures."""
    key_cols = [
        "A_frequency", "TXT_frequency", "NULL_frequency", "CNAME_frequency",
        "rr_count", "rr_name_entropy", "rr_name_length", "ttl_mean", "ttl_variance",
    ]
    rows = []
    for col in key_cols:
        lag1_vals, lag5_vals = [], []
        for _, grp in df_sf.groupby("capture_id", sort=False):
            s = grp[col].astype(float)
            if s.std() > 1e-9 and len(s) > 10:
                c1 = s.autocorr(lag=1)
                c5 = s.autocorr(lag=5)
                if not np.isnan(c1):
                    lag1_vals.append(c1)
                if not np.isnan(c5):
                    lag5_vals.append(c5)
        rows.append({
            "feature": col,
            "mean_lag1_autocorr": round(float(np.mean(lag1_vals)), 4) if lag1_vals else 0.0,
            "mean_lag5_autocorr": round(float(np.mean(lag5_vals)), 4) if lag5_vals else 0.0,
        })
    return pd.DataFrame(rows)


def run_exp1(csv_root: str, out_dir: str) -> pd.DataFrame:
    print("\n================ EXP-1: TEMPORAL LEAKAGE QUANTIFICATION (EXF-2021) ================")
    df_sl = load_exf2021_stateless(csv_root)
    df_sf = load_exf2021_stateful(csv_root)
    print(f"Loaded Stateless: {df_sl.shape} | Stateful: {df_sf.shape}")

    # Save autocorrelation verification table
    ac_df = compute_stateful_autocorrelation(df_sf)
    ac_df.to_csv(os.path.join(out_dir, "exp1_stateful_autocorrelation.csv"), index=False)
    print("\nStateful Lag-1 / Lag-5 Autocorrelation:")
    print(ac_df.to_string(index=False))

    results = []
    feature_importances = []

    for modality, df, feat_cols in [
        ("Stateless (12-D)", df_sl, STATELESS_FEATURE_COLS),
        ("Stateful (26-D)", df_sf, STATEFUL_FEATURE_COLS),
    ]:
        splits = [
            random_stratified_split(df, feat_cols),
            within_capture_chronological_purge_split(df, feat_cols, purge_packets=100),
            capture_isolated_chronological_split(df, feat_cols, purge_packets=100),
        ]
        for sb in splits:
            X_tr, X_va, X_te, _ = fit_transform_train_only(sb.X_train, sb.X_val, sb.X_test)
            for model_name, fn in [
                ("Random Forest", train_eval_random_forest),
                ("XGBoost", train_eval_xgboost),
            ]:
                clf, metrics, _, _ = fn(X_tr, sb.y_train, X_va, sb.y_val, X_te, sb.y_test)
                row = {
                    "experiment": "Exp-1",
                    "modality": modality,
                    "split_protocol": sb.name,
                    "model": model_name,
                    "n_train": len(sb.y_train),
                    "n_test": len(sb.y_test),
                    **metrics,
                }
                results.append(row)
                print(
                    f"  [{modality:16s}] {sb.name:44s} | {model_name:13s} -> "
                    f"F1={metrics['f1_binary']:.4f}, Rec={metrics['recall_tpr']:.4f}, "
                    f"FPR={metrics['fpr']:.4f}, AUC={metrics['roc_auc']:.4f}, Lat={metrics['latency_ms_per_1k']:.2f}ms/1k"
                )

                # Save top feature importances for Capture-Isolated protocol
                if "Capture-Isolated" in sb.name and hasattr(clf, "feature_importances_"):
                    for f_name, imp in zip(feat_cols, clf.feature_importances_):
                        feature_importances.append({
                            "modality": modality,
                            "model": model_name,
                            "feature": f_name,
                            "importance": round(float(imp), 5),
                        })

    res_df = pd.DataFrame(results)
    res_df.to_csv(os.path.join(out_dir, "exp1_temporal_leakage_results.csv"), index=False)
    pd.DataFrame(feature_importances).to_csv(
        os.path.join(out_dir, "exp1_feature_importances.csv"), index=False
    )
    return res_df


def run_exp2(csv_root: str, out_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print("\n================ EXP-2: LOW-AND-SLOW STEALTH SENSITIVITY (HEAVY vs. LIGHT) ================")
    df_sl = load_exf2021_stateless(csv_root)
    df_sf = load_exf2021_stateful(csv_root)

    regime_rows = []
    payload_rows = []

    for modality, df, feat_cols in [
        ("Stateless (12-D)", df_sl, STATELESS_FEATURE_COLS),
        ("Stateful (26-D)", df_sf, STATEFUL_FEATURE_COLS),
    ]:
        bundle = exp2_heavy_vs_light_split(df, feat_cols, purge_packets=100)
        X_tr, X_va, X_te_heavy, scaler = fit_transform_train_only(
            bundle["X_train"], bundle["X_val"], bundle["X_test_heavy"]
        )
        X_te_light = scaler.transform(bundle["X_test_light"]).astype(np.float32)

        y_tr, y_va = bundle["y_train"], bundle["y_val"]
        y_heavy, y_light = bundle["y_test_heavy"], bundle["y_test_light"]
        meta_heavy, meta_light = bundle["meta_heavy"], bundle["meta_light"]

        runners = [
            ("Random Forest", lambda Xte, yte: train_eval_random_forest(X_tr, y_tr, X_va, y_va, Xte, yte)),
            ("XGBoost", lambda Xte, yte: train_eval_xgboost(X_tr, y_tr, X_va, y_va, Xte, yte)),
            ("Isolation Forest (1% FPR)", lambda Xte, yte: train_eval_isolation_forest(X_tr, y_tr, X_va, y_va, Xte, yte, target_fpr=0.01)),
        ]

        for model_name, run_fn in runners:
            # Train once on Heavy-only early captures by fitting on heavy test call, then reuse clf for light
            clf, m_heavy, pred_h, score_h = run_fn(X_te_heavy, y_heavy)
            regime_rows.append({
                "experiment": "Exp-2",
                "modality": modality,
                "model": model_name,
                "eval_regime": "Heavy (Held-Out)",
                **m_heavy,
            })

            # Evaluate the exact same fitted model on Light low-and-slow traffic
            import time
            t0 = time.perf_counter()
            if "Isolation Forest" in model_name:
                val_ben = X_va[y_va == 0]
                thr = float(np.quantile(-clf.score_samples(val_ben), 0.99))
                score_l = -clf.score_samples(X_te_light)
                pred_l = (score_l > thr).astype(np.int8)
            else:
                score_l = clf.predict_proba(X_te_light)[:, 1]
                pred_l = (score_l >= 0.5).astype(np.int8)
            infer_l = time.perf_counter() - t0
            m_light = compute_security_metrics(y_light, pred_l, score_l, infer_l)
            regime_rows.append({
                "experiment": "Exp-2",
                "modality": modality,
                "model": model_name,
                "eval_regime": "Light (Low-and-Slow)",
                **m_light,
            })

            print(
                f"  [{modality:16s}] {model_name:25s} | "
                f"Heavy Rec={m_heavy['recall_tpr']:.4f} (FPR={m_heavy['fpr']:.4f}) | "
                f"Light Rec={m_light['recall_tpr']:.4f} (FNR={m_light['fnr']:.4f}, FPR={m_light['fpr']:.4f})"
            )

            # Per-payload breakdown on Light attack captures (all 6 file payload types)
            for ptype in ["audio", "compressed", "exe", "image", "text", "video"]:
                mask_p = (meta_light["payload_type"] == ptype).to_numpy()
                if mask_p.sum() == 0:
                    continue
                rec_p = float(np.mean(pred_l[mask_p] == 1))
                payload_rows.append({
                    "modality": modality,
                    "model": model_name,
                    "regime": "Light",
                    "payload_type": ptype,
                    "n_samples": int(mask_p.sum()),
                    "recall_tpr": round(rec_p, 4),
                    "fnr": round(1.0 - rec_p, 4),
                })

            # Also record Heavy held-out payloads (video, exe)
            for ptype in ["video", "exe"]:
                mask_p = (meta_heavy["payload_type"] == ptype).to_numpy()
                if mask_p.sum() == 0:
                    continue
                rec_p = float(np.mean(pred_h[mask_p] == 1))
                payload_rows.append({
                    "modality": modality,
                    "model": model_name,
                    "regime": "Heavy",
                    "payload_type": ptype,
                    "n_samples": int(mask_p.sum()),
                    "recall_tpr": round(rec_p, 4),
                    "fnr": round(1.0 - rec_p, 4),
                })

    reg_df = pd.DataFrame(regime_rows)
    pay_df = pd.DataFrame(payload_rows)
    reg_df.to_csv(os.path.join(out_dir, "exp2_stealth_regime_results.csv"), index=False)
    pay_df.to_csv(os.path.join(out_dir, "exp2_stealth_payload_breakdown.csv"), index=False)
    return reg_df, pay_df


def run_exp3_and_exp4(loto_data_path: str, out_dir: str, tag: str = "") -> pd.DataFrame:
    import time
    from sklearn.ensemble import IsolationForest, RandomForestClassifier
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier
    from models import calibrate_threshold_at_fpr

    print(f"\n================ EXP-3 & EXP-4: LOTO CROSS-TOOL & SUPERVISED vs. UNSUPERVISED ({loto_data_path}) ================")
    df = load_unified_loto_dataset(loto_data_path)
    print(f"Loaded Unified 15-D dataset: {df.shape}")
    print("Tool distribution:\n", df.groupby(["label", "tool_name"]).size())

    folds = list(iter_loto_folds(df, UNIFIED_15_FEATURE_COLS))
    assert len(folds) > 0, "No LOTO folds generated!"

    # --- Train Unsupervised Models ONCE strictly on benign train split (identical across all LOTO folds) ---
    first_sb = folds[0][1]
    X_ben_tr_raw = first_sb.X_train[first_sb.y_train == 0]
    X_ben_va_raw = first_sb.X_val[first_sb.y_val == 0]
    ben_te_mask0 = (first_sb.y_test == 0)
    X_ben_te_raw = first_sb.X_test[ben_te_mask0]
    meta_ben_te = first_sb.meta_test[ben_te_mask0].reset_index(drop=True)
    wc_mask_ben = (meta_ben_te["tool_name"] == "wildcard").to_numpy()
    print(f"\nBenign partition sizes -> Train: {len(X_ben_tr_raw):,} | Val: {len(X_ben_va_raw):,} | Test: {len(X_ben_te_raw):,} (Wildcard in Test: {int(wc_mask_ben.sum()):,})")

    unsup_scaler = StandardScaler()
    X_ben_tr_u = unsup_scaler.fit_transform(X_ben_tr_raw).astype(np.float32)
    X_ben_va_u = unsup_scaler.transform(X_ben_va_raw).astype(np.float32)
    X_ben_te_u = unsup_scaler.transform(X_ben_te_raw).astype(np.float32)

    print("Fitting Isolation Forest (200 iTrees, psi=256) strictly on benign inliers...")
    iforest = IsolationForest(n_estimators=200, max_samples=256, n_jobs=-1, random_state=42)
    iforest.fit(X_ben_tr_u)
    if_thr = calibrate_threshold_at_fpr(-iforest.score_samples(X_ben_va_u), target_fpr=0.01)
    t0 = time.perf_counter()
    if_ben_te_scores = -iforest.score_samples(X_ben_te_u)
    if_ben_te_time = time.perf_counter() - t0

    print("Fitting Local Outlier Factor (novelty=True, k=20) strictly on benign inliers (15,000 stratified subsample)...")
    rng = np.random.default_rng(42)
    if len(X_ben_tr_u) > 15000:
        sub_idx = rng.choice(len(X_ben_tr_u), size=15000, replace=False)
        X_lof_fit = X_ben_tr_u[sub_idx]
    else:
        X_lof_fit = X_ben_tr_u
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=-1)
    lof.fit(X_lof_fit)
    # Calibrate LOF threshold on up to 60,000 benign validation rows for speed & precision
    if len(X_ben_va_u) > 60000:
        va_sub = rng.choice(len(X_ben_va_u), size=60000, replace=False)
        lof_va_scores = -lof.score_samples(X_ben_va_u[va_sub])
    else:
        lof_va_scores = -lof.score_samples(X_ben_va_u)
    lof_thr = calibrate_threshold_at_fpr(lof_va_scores, target_fpr=0.01)
    t0 = time.perf_counter()
    lof_ben_te_scores = -lof.score_samples(X_ben_te_u)
    lof_ben_te_time = time.perf_counter() - t0

    rows = []
    for held_out_tool, sb in folds:
        print(f"\n--- LOTO Fold: Held-Out Tool = {held_out_tool} (Train={len(sb.y_train):,}, Test={len(sb.y_test):,}) ---")
        X_tr, X_va, X_te, _ = fit_transform_train_only(sb.X_train, sb.X_val, sb.X_test)
        meta_te = sb.meta_test
        wildcard_mask = (meta_te["tool_name"] == "wildcard").to_numpy()
        val_ben_mask = (sb.y_val == 0)

        # 1. Random Forest (trained ONCE per fold, evaluated at Default 0.5 & Calibrated 1% FPR)
        rf_max_samples = min(250000, len(X_tr)) if len(X_tr) > 250000 else None
        rf = RandomForestClassifier(
            n_estimators=200,
            max_samples=rf_max_samples,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        )
        rf.fit(X_tr, sb.y_train)
        t0 = time.perf_counter()
        rf_scores = rf.predict_proba(X_te)[:, 1]
        rf_infer_s = time.perf_counter() - t0
        rf_val_ben_scores = rf.predict_proba(X_va[val_ben_mask])[:, 1]
        rf_thr_1fpr = calibrate_threshold_at_fpr(rf_val_ben_scores, target_fpr=0.01)

        for m_label, y_pred in [
            ("Random Forest (Default 0.5)", (rf_scores >= 0.5).astype(np.int8)),
            ("Random Forest (1% FPR)", (rf_scores > rf_thr_1fpr).astype(np.int8)),
        ]:
            m = compute_security_metrics(sb.y_test, y_pred, rf_scores, rf_infer_s)
            wc_fpr = float(np.mean(y_pred[wildcard_mask] == 1)) if wildcard_mask.sum() > 0 else np.nan
            rows.append({"experiment": "Exp-3/4", "held_out_tool": held_out_tool, "paradigm": "Supervised", "model": m_label, "wildcard_fpr": round(wc_fpr, 4) if not np.isnan(wc_fpr) else np.nan, **m})
            print(f"  {m_label:27s} -> Rec={m['recall_tpr']:.4f}, F1={m['f1_binary']:.4f}, FPR={m['fpr']:.4f}, WC-FPR={wc_fpr:.4f}, AUC={m['roc_auc']:.4f}, Lat={m['latency_ms_per_1k']:.2f}ms/1k")

        # 2. XGBoost (trained ONCE per fold, evaluated at Default 0.5 & Calibrated 1% FPR)
        n_neg = int(np.sum(sb.y_train == 0))
        n_pos = int(np.sum(sb.y_train == 1))
        xgb = XGBClassifier(
            n_estimators=200,
            learning_rate=0.08,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=float(n_neg / max(1, n_pos)),
            reg_alpha=0.1,
            reg_lambda=1.0,
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=-1,
            random_state=42,
        )
        xgb.fit(X_tr, sb.y_train)
        t0 = time.perf_counter()
        xgb_scores = xgb.predict_proba(X_te)[:, 1]
        xgb_infer_s = time.perf_counter() - t0
        xgb_val_ben_scores = xgb.predict_proba(X_va[val_ben_mask])[:, 1]
        xgb_thr_1fpr = calibrate_threshold_at_fpr(xgb_val_ben_scores, target_fpr=0.01)

        for m_label, y_pred in [
            ("XGBoost (Default 0.5)", (xgb_scores >= 0.5).astype(np.int8)),
            ("XGBoost (1% FPR)", (xgb_scores > xgb_thr_1fpr).astype(np.int8)),
        ]:
            m = compute_security_metrics(sb.y_test, y_pred, xgb_scores, xgb_infer_s)
            wc_fpr = float(np.mean(y_pred[wildcard_mask] == 1)) if wildcard_mask.sum() > 0 else np.nan
            rows.append({"experiment": "Exp-3/4", "held_out_tool": held_out_tool, "paradigm": "Supervised", "model": m_label, "wildcard_fpr": round(wc_fpr, 4) if not np.isnan(wc_fpr) else np.nan, **m})
            print(f"  {m_label:27s} -> Rec={m['recall_tpr']:.4f}, F1={m['f1_binary']:.4f}, FPR={m['fpr']:.4f}, WC-FPR={wc_fpr:.4f}, AUC={m['roc_auc']:.4f}, Lat={m['latency_ms_per_1k']:.2f}ms/1k")

        # 3 & 4. Unsupervised Isolation Forest & LOF (score only the held-out attack tool, combine with cached ben_te scores!)
        atk_mask_te = (sb.y_test == 1)
        X_atk_te_u = unsup_scaler.transform(sb.X_test[atk_mask_te]).astype(np.float32)
        y_te_u = np.concatenate([np.zeros(len(X_ben_te_u), dtype=np.int8), np.ones(len(X_atk_te_u), dtype=np.int8)])

        t0 = time.perf_counter()
        if_atk_scores = -iforest.score_samples(X_atk_te_u)
        if_tot_time = if_ben_te_time + (time.perf_counter() - t0)
        if_all_scores = np.concatenate([if_ben_te_scores, if_atk_scores])
        if_pred = (if_all_scores > if_thr).astype(np.int8)
        m_if = compute_security_metrics(y_te_u, if_pred, if_all_scores, if_tot_time)
        wc_if = float(np.mean(if_pred[:len(X_ben_te_u)][wc_mask_ben] == 1)) if wc_mask_ben.sum() > 0 else np.nan
        rows.append({"experiment": "Exp-3/4", "held_out_tool": held_out_tool, "paradigm": "Unsupervised", "model": "Isolation Forest (1% FPR)", "wildcard_fpr": round(wc_if, 4) if not np.isnan(wc_if) else np.nan, **m_if})
        print(f"  {'Isolation Forest (1% FPR)':27s} -> Rec={m_if['recall_tpr']:.4f}, F1={m_if['f1_binary']:.4f}, FPR={m_if['fpr']:.4f}, WC-FPR={wc_if:.4f}, AUC={m_if['roc_auc']:.4f}, Lat={m_if['latency_ms_per_1k']:.2f}ms/1k")

        t0 = time.perf_counter()
        lof_atk_scores = -lof.score_samples(X_atk_te_u)
        lof_tot_time = lof_ben_te_time + (time.perf_counter() - t0)
        lof_all_scores = np.concatenate([lof_ben_te_scores, lof_atk_scores])
        lof_pred = (lof_all_scores > lof_thr).astype(np.int8)
        m_lof = compute_security_metrics(y_te_u, lof_pred, lof_all_scores, lof_tot_time)
        wc_lof = float(np.mean(lof_pred[:len(X_ben_te_u)][wc_mask_ben] == 1)) if wc_mask_ben.sum() > 0 else np.nan
        rows.append({"experiment": "Exp-3/4", "held_out_tool": held_out_tool, "paradigm": "Unsupervised", "model": "LOF (1% FPR)", "wildcard_fpr": round(wc_lof, 4) if not np.isnan(wc_lof) else np.nan, **m_lof})
        print(f"  {'LOF (1% FPR)':27s} -> Rec={m_lof['recall_tpr']:.4f}, F1={m_lof['f1_binary']:.4f}, FPR={m_lof['fpr']:.4f}, WC-FPR={wc_lof:.4f}, AUC={m_lof['roc_auc']:.4f}, Lat={m_lof['latency_ms_per_1k']:.2f}ms/1k")

    res_df = pd.DataFrame(rows)
    suffix = f"_{tag}" if tag else ""
    out_csv = os.path.join(out_dir, f"exp3_exp4_loto_results{suffix}.csv")
    res_df.to_csv(out_csv, index=False)

    summary = (
        res_df.groupby(["paradigm", "model"], as_index=False)[
            ["precision", "recall_tpr", "f1_binary", "fpr", "wildcard_fpr", "roc_auc", "pr_auc", "latency_ms_per_1k"]
        ]
        .mean()
        .round(4)
    )
    summary.to_csv(os.path.join(out_dir, f"exp3_exp4_loto_summary{suffix}.csv"), index=False)
    print("\nLOTO Macro-Averaged Summary:")
    print(summary.to_string(index=False))
    return res_df


def main() -> None:
    parser = argparse.ArgumentParser(description="CS_HW5 Person 2 ML Benchmark Runner")
    parser.add_argument("--exp", nargs="+", type=int, default=[1, 2], help="Experiment numbers to run (1, 2, 3, 4)")
    parser.add_argument("--cic-csv-root", type=str, default=os.path.join("hw3", "CIC Dataset", "CSV"))
    parser.add_argument("--loto-data", type=str, default=os.path.join("hw5", "data_processed", "unified_loto_15f.parquet"))
    parser.add_argument("--out-dir", type=str, default=os.path.join("hw5", "results"))
    parser.add_argument("--tag", type=str, default="", help="Optional suffix for LOTO outputs (e.g. 'mock')")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    exps = set(args.exp)

    if 1 in exps:
        run_exp1(args.cic_csv_root, args.out_dir)
    if 2 in exps:
        run_exp2(args.cic_csv_root, args.out_dir)
    if 3 in exps or 4 in exps:
        if not os.path.exists(args.loto_data):
            raise FileNotFoundError(
                f"LOTO dataset not found at {args.loto_data}. "
                f"Run generate_mock_loto.py for pipeline testing, or place Person 1's unified_loto_15f.parquet there."
            )
        run_exp3_and_exp4(args.loto_data, args.out_dir, tag=args.tag)

    print(f"\nAll requested experiments {sorted(exps)} completed. Outputs saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
