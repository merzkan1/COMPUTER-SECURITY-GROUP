"""
leakage_splitters.py
Implements all partitioning and scaling protocols defined in Section 3 of the report:
  1. Stratified Random 70/15/15 Split (baseline, leakage-prone)
  2. Within-Capture Chronological Split with 100-packet Purge Buffer
  3. Strict Capture-Isolated Chronological Split with 100-packet Boundary Purge Buffer
  4. Leave-One-Tool-Out (LOTO) Cross-Tool Splitter for Exp-3 & Exp-4
  5. Train-Only StandardScaler wrapper preventing distributional snooping
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42


@dataclass
class SplitBundle:
    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    meta_test: pd.DataFrame


def fit_transform_train_only(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Fits StandardScaler strictly on X_train and transforms val/test without refitting."""
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train).astype(np.float32)
    X_va_s = scaler.transform(X_val).astype(np.float32)
    X_te_s = scaler.transform(X_test).astype(np.float32)
    return X_tr_s, X_va_s, X_te_s, scaler


def random_stratified_split(
    df: pd.DataFrame,
    feature_cols: List[str],
    seed: int = SEED,
) -> SplitBundle:
    """Conventional stratified random 70% / 15% / 15% split (leakage-prone baseline)."""
    idx = np.arange(len(df))
    y = df["label"].to_numpy()
    idx_train, idx_tmp, _, y_tmp = train_test_split(
        idx, y, test_size=0.30, stratify=y, random_state=seed
    )
    idx_val, idx_test = train_test_split(
        idx_tmp, test_size=0.50, stratify=y_tmp, random_state=seed
    )

    return SplitBundle(
        name="Random 70/15/15",
        X_train=df.iloc[idx_train][feature_cols].to_numpy(dtype=np.float32),
        y_train=df.iloc[idx_train]["label"].to_numpy(dtype=np.int8),
        X_val=df.iloc[idx_val][feature_cols].to_numpy(dtype=np.float32),
        y_val=df.iloc[idx_val]["label"].to_numpy(dtype=np.int8),
        X_test=df.iloc[idx_test][feature_cols].to_numpy(dtype=np.float32),
        y_test=df.iloc[idx_test]["label"].to_numpy(dtype=np.int8),
        meta_test=df.iloc[idx_test][["label", "regime", "payload_type", "capture_id"]].reset_index(drop=True),
    )


def within_capture_chronological_purge_split(
    df: pd.DataFrame,
    feature_cols: List[str],
    purge_packets: int = 100,
) -> SplitBundle:
    """
    Chronologically partitions EACH capture into 70% train / 15% val / 15% test,
    discarding `purge_packets` rows at each split boundary so sliding windows cannot overlap.
    """
    tr_idx, va_idx, te_idx = [], [], []
    for _, grp in df.groupby("capture_id", sort=False):
        idxs = grp.index.to_numpy()
        n = len(idxs)
        p = min(purge_packets, max(0, (n - 30) // 6))
        t1 = int(n * 0.70)
        t2 = int(n * 0.85)
        tr_end = max(1, t1 - p)
        va_start = min(n - 2, t1)
        va_end = max(va_start + 1, t2 - p)
        te_start = min(n - 1, t2)

        tr_idx.append(idxs[:tr_end])
        va_idx.append(idxs[va_start:va_end])
        te_idx.append(idxs[te_start:])

    tr_idx = np.concatenate(tr_idx)
    va_idx = np.concatenate(va_idx)
    te_idx = np.concatenate(te_idx)

    return SplitBundle(
        name=f"Chrono Within-Cap ({purge_packets}-pkt Purge)",
        X_train=df.loc[tr_idx, feature_cols].to_numpy(dtype=np.float32),
        y_train=df.loc[tr_idx, "label"].to_numpy(dtype=np.int8),
        X_val=df.loc[va_idx, feature_cols].to_numpy(dtype=np.float32),
        y_val=df.loc[va_idx, "label"].to_numpy(dtype=np.int8),
        X_test=df.loc[te_idx, feature_cols].to_numpy(dtype=np.float32),
        y_test=df.loc[te_idx, "label"].to_numpy(dtype=np.int8),
        meta_test=df.loc[te_idx, ["label", "regime", "payload_type", "capture_id"]].reset_index(drop=True),
    )


def capture_isolated_chronological_split(
    df: pd.DataFrame,
    feature_cols: List[str],
    purge_packets: int = 100,
) -> SplitBundle:
    """
    Strict capture-isolated chronological split on CIC-Bell-DNS-EXF-2021 (Nov 20-25, 2020):
      - Train (Nov 20-22): benign_1, benign_2, light_benign, benign_heavy_1,
                           light_audio, light_compressed, light_exe, light_image,
                           heavy_audio, heavy_compressed
      - Val   (Nov 23):    benign_heavy_2, heavy_image, light_text
      - Test  (Nov 24-25): benign_heavy_3, heavy_text, heavy_video, heavy_exe, light_video
    Additionally applies a `purge_packets` edge trim on every capture boundary.
    """
    train_caps = {
        "benign_1", "benign_2", "light_benign", "benign_heavy_1",
        "light_audio", "light_compressed", "light_exe", "light_image",
        "heavy_audio", "heavy_compressed",
    }
    val_caps = {"benign_heavy_2", "heavy_image", "light_text"}
    test_caps = {"benign_heavy_3", "heavy_text", "heavy_video", "heavy_exe", "light_video"}

    def _trim_boundary(sub_df: pd.DataFrame) -> pd.DataFrame:
        parts = []
        for _, grp in sub_df.groupby("capture_id", sort=False):
            if len(grp) > 2 * purge_packets + 50:
                parts.append(grp.iloc[purge_packets:-purge_packets])
            else:
                parts.append(grp)
        return pd.concat(parts, ignore_index=True)

    tr_df = _trim_boundary(df[df["capture_id"].isin(train_caps)])
    va_df = _trim_boundary(df[df["capture_id"].isin(val_caps)])
    te_df = _trim_boundary(df[df["capture_id"].isin(test_caps)])

    return SplitBundle(
        name=f"Chrono Capture-Isolated ({purge_packets}-pkt Purge)",
        X_train=tr_df[feature_cols].to_numpy(dtype=np.float32),
        y_train=tr_df["label"].to_numpy(dtype=np.int8),
        X_val=va_df[feature_cols].to_numpy(dtype=np.float32),
        y_val=va_df["label"].to_numpy(dtype=np.int8),
        X_test=te_df[feature_cols].to_numpy(dtype=np.float32),
        y_test=te_df["label"].to_numpy(dtype=np.int8),
        meta_test=te_df[["label", "regime", "payload_type", "capture_id"]].reset_index(drop=True),
    )


def exp2_heavy_vs_light_split(
    df: pd.DataFrame,
    feature_cols: List[str],
    purge_packets: int = 100,
) -> Dict[str, object]:
    """
    Experiment 2 (Low-and-Slow Stealth Sensitivity):
    Trains strictly on earlier captures (`benign_1`, `benign_2`, `benign_heavy_1`,
    `heavy_audio`, `heavy_compressed`, `heavy_image`), validates on (`benign_heavy_2`, `heavy_text`),
    and evaluates separately on:
      - Held-out Heavy test captures (`benign_heavy_3`, `heavy_video`, `heavy_exe`)
      - All 6 Light low-and-slow captures (`light_benign`, `light_audio`, `light_compressed`,
        `light_exe`, `light_image`, `light_text`, `light_video`)
    """
    train_caps = {"benign_1", "benign_2", "benign_heavy_1", "heavy_audio", "heavy_compressed", "heavy_image"}
    val_caps = {"benign_heavy_2", "heavy_text"}
    test_heavy_caps = {"benign_heavy_3", "heavy_video", "heavy_exe"}
    test_light_caps = {
        "light_benign", "light_audio", "light_compressed",
        "light_exe", "light_image", "light_text", "light_video",
    }

    def _trim(sub: pd.DataFrame) -> pd.DataFrame:
        out = []
        for _, g in sub.groupby("capture_id", sort=False):
            if len(g) > 2 * purge_packets + 50:
                out.append(g.iloc[purge_packets:-purge_packets])
            else:
                out.append(g)
        return pd.concat(out, ignore_index=True)

    tr = _trim(df[df["capture_id"].isin(train_caps)])
    va = _trim(df[df["capture_id"].isin(val_caps)])
    te_heavy = _trim(df[df["capture_id"].isin(test_heavy_caps)])
    te_light = _trim(df[df["capture_id"].isin(test_light_caps)])

    return {
        "X_train": tr[feature_cols].to_numpy(dtype=np.float32),
        "y_train": tr["label"].to_numpy(dtype=np.int8),
        "X_val": va[feature_cols].to_numpy(dtype=np.float32),
        "y_val": va["label"].to_numpy(dtype=np.int8),
        "X_test_heavy": te_heavy[feature_cols].to_numpy(dtype=np.float32),
        "y_test_heavy": te_heavy["label"].to_numpy(dtype=np.int8),
        "meta_heavy": te_heavy[["label", "regime", "payload_type", "capture_id"]].reset_index(drop=True),
        "X_test_light": te_light[feature_cols].to_numpy(dtype=np.float32),
        "y_test_light": te_light["label"].to_numpy(dtype=np.int8),
        "meta_light": te_light[["label", "regime", "payload_type", "capture_id"]].reset_index(drop=True),
    }


def iter_loto_folds(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_tools: List[str] | None = None,
    seed: int = SEED,
) -> Iterator[Tuple[str, SplitBundle]]:
    """
    Leave-One-Tool-Out (LOTO) generator for Exp-3 and Exp-4.
    - Benign traffic (`normal` and `wildcard`) is partitioned by `source_file` (or chronologically if
      a single file exists) into 70% train / 15% val / 15% test so no benign PCAP leaks across splits.
    - In each fold k, held-out tool T_k is completely removed from train/val and placed in test.
    """
    benign_df = df[df["label"] == 0].copy()
    attack_df = df[df["label"] == 1].copy()

    available_tools = sorted(attack_df["tool_name"].unique().tolist())
    if target_tools is None:
        target_tools = available_tools
    else:
        target_tools = [t for t in target_tools if t in available_tools]

    # Split benign traffic cleanly by source_file, stratified by benign subtype (normal vs. wildcard)
    rng = np.random.default_rng(seed)
    ben_tr_parts, ben_va_parts, ben_te_parts = [], [], []
    for _, sub_ben in benign_df.groupby("tool_name", sort=True):
        sub_files = sorted(sub_ben["source_file"].unique().tolist())
        if len(sub_files) >= 6:
            shuffled = rng.permutation(sub_files)
            n_f = len(shuffled)
            c1 = max(1, int(round(0.70 * n_f)))
            c2 = max(c1 + 1, int(round(0.85 * n_f)))
            f_tr = set(shuffled[:c1])
            f_va = set(shuffled[c1:c2])
            f_te = set(shuffled[c2:])
            ben_tr_parts.append(sub_ben[sub_ben["source_file"].isin(f_tr)])
            ben_va_parts.append(sub_ben[sub_ben["source_file"].isin(f_va)])
            ben_te_parts.append(sub_ben[sub_ben["source_file"].isin(f_te)])
        else:
            for _, g in sub_ben.groupby("source_file", sort=False):
                n = len(g)
                ben_tr_parts.append(g.iloc[: int(0.70 * n)])
                ben_va_parts.append(g.iloc[int(0.70 * n) : int(0.85 * n)])
                ben_te_parts.append(g.iloc[int(0.85 * n) :])

    ben_tr = pd.concat(ben_tr_parts, ignore_index=True)
    ben_va = pd.concat(ben_va_parts, ignore_index=True)
    ben_te = pd.concat(ben_te_parts, ignore_index=True)

    for held_out_tool in target_tools:
        atk_held = attack_df[attack_df["tool_name"] == held_out_tool]
        atk_other = attack_df[attack_df["tool_name"] != held_out_tool]

        # Split K-1 training tools into 85% train / 15% val chronologically per source_file
        tr_a_parts, va_a_parts = [], []
        for _, g in atk_other.groupby("source_file", sort=False):
            n = len(g)
            cut = max(1, int(0.85 * n))
            tr_a_parts.append(g.iloc[:cut])
            va_a_parts.append(g.iloc[cut:])
        atk_tr = pd.concat(tr_a_parts, ignore_index=True)
        atk_va = pd.concat(va_a_parts, ignore_index=True)

        tr_df = pd.concat([ben_tr, atk_tr], ignore_index=True)
        va_df = pd.concat([ben_va, atk_va], ignore_index=True)
        te_df = pd.concat([ben_te, atk_held], ignore_index=True)

        yield held_out_tool, SplitBundle(
            name=f"LOTO_heldout_{held_out_tool}",
            X_train=tr_df[feature_cols].to_numpy(dtype=np.float32),
            y_train=tr_df["label"].to_numpy(dtype=np.int8),
            X_val=va_df[feature_cols].to_numpy(dtype=np.float32),
            y_val=va_df["label"].to_numpy(dtype=np.int8),
            X_test=te_df[feature_cols].to_numpy(dtype=np.float32),
            y_test=te_df["label"].to_numpy(dtype=np.int8),
            meta_test=te_df[["label", "tool_name", "source_file"]].reset_index(drop=True),
        )
