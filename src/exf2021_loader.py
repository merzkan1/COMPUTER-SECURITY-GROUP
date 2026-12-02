"""
exf2021_loader.py
Loads and sanitizes all 32 CSV files of CIC-Bell-DNS-EXF-2021 directly from ZIP archives.
- Strips shortcut / identifier columns (timestamp, sld, subdomain in stateless; rr in stateful).
- Converts stringified Python sets/lists/dicts in stateful tables to pure numeric cardinalities
  so models never memorize raw IPs, hostnames, ASNs, or domain strings.
- Preserves metadata columns (label, regime, payload_type, capture_id, row_order) for
  chronological and capture-isolated splitting.
"""

from __future__ import annotations

import glob
import os
import re
import zipfile
from typing import Tuple

import numpy as np
import pandas as pd

STATELESS_FEATURE_COLS = [
    "FQDN_count",
    "subdomain_length",
    "upper",
    "lower",
    "numeric",
    "entropy",
    "special",
    "labels",
    "labels_max",
    "labels_average",
    "longest_word_len",
    "len",
]

STATEFUL_FEATURE_COLS = [
    "A_frequency",
    "NS_frequency",
    "CNAME_frequency",
    "SOA_frequency",
    "NULL_frequency",
    "PTR_frequency",
    "HINFO_frequency",
    "MX_frequency",
    "TXT_frequency",
    "AAAA_frequency",
    "SRV_frequency",
    "OPT_frequency",
    "rr_type",
    "rr_count",
    "rr_name_entropy",
    "rr_name_length",
    "distinct_ns",
    "distinct_ip",
    "unique_country",
    "unique_asn",
    "distinct_domains",
    "reverse_dns",
    "a_records",
    "unique_ttl",
    "ttl_mean",
    "ttl_variance",
]

UNIFIED_15_FEATURE_COLS = [
    "qname_len",
    "sub_len",
    "label_cnt",
    "max_label_len",
    "avg_label_len",
    "upper_ratio",
    "lower_ratio",
    "digit_ratio",
    "special_ratio",
    "shannon_entropy",
    "qtype_id",
    "win_qps_rate",
    "win_unique_qname_ratio",
    "win_txt_null_cname_ratio",
    "win_iat_mean",
]

# Chronological rank of each capture derived from verified EXF-2021 packet timestamps (Nov 20-25, 2020)
CAPTURE_CHRONO_ORDER = {
    "benign_1": 1,
    "benign_2": 2,
    "light_benign": 3,
    "light_audio": 4,
    "light_compressed": 5,
    "light_exe": 6,
    "light_image": 7,
    "light_text": 8,
    "light_video": 9,
    "benign_heavy_1": 10,
    "heavy_audio": 11,
    "heavy_compressed": 12,
    "benign_heavy_2": 13,
    "heavy_image": 14,
    "heavy_text": 15,
    "benign_heavy_3": 16,
    "heavy_video": 17,
    "heavy_exe": 18,
}


def _parse_capture_meta(member_name: str) -> Tuple[int, str, str, str]:
    """
    Extracts (label, regime, payload_type, capture_id) from a CSV filename inside the ZIP.
    """
    base = os.path.basename(member_name).lower()
    # Remove prefix & suffix: e.g. stateful_features-_light_benign.pcap.csv -> light_benign
    cap = re.sub(r"^(stateless|stateful)_features-?_?", "", base)
    cap = re.sub(r"\.pcap\.csv$", "", cap)

    if "benign" in cap:
        label = 0
        payload_type = "benign"
        if "heavy" in cap:
            regime = "heavy_benign"
        elif "light" in cap:
            regime = "light_benign"
        else:
            regime = "standalone_benign"
    else:
        label = 1
        if cap.startswith("heavy_"):
            regime = "heavy"
            payload_type = cap.replace("heavy_", "")
        elif cap.startswith("light_"):
            regime = "light"
            payload_type = cap.replace("light_", "")
        else:
            regime = "attack"
            payload_type = cap

    return label, regime, payload_type, cap


def _count_collection_cardinality(series: pd.Series) -> np.ndarray:
    """
    Vectorized conversion of stringified Python sets/lists/dicts (e.g. "{'US', 'CA'}", "[1, 1]",
    "{'1.2.3.4': {'a.com'}}", "set()", "{}", "[]") into pure numeric element counts without
    retaining raw strings or invoking slow ast.literal_eval.
    """
    s = series.fillna("").astype(str).str.strip()
    is_empty = s.isin(["", "set()", "{}", "[]", "nan", "None", "unknown", "{None}"])
    # Count commas + 1 for non-empty collections; for dicts like {'ip': {'dom'}}, count top-level keys via ':'
    has_colon = s.str.contains(":", regex=False)
    comma_cnt = s.str.count(",") + 1
    colon_cnt = s.str.count(":")
    counts = np.where(is_empty, 0, np.where(has_colon, colon_cnt, comma_cnt))
    return counts.astype(np.float32)


def _encode_reverse_dns(series: pd.Series) -> np.ndarray:
    """Binary indicator: 1 if reverse DNS string is resolved (not 'unknown'/empty), else 0."""
    s = series.fillna("unknown").astype(str).str.strip().str.lower()
    return (~s.isin(["", "unknown", "nan", "none"])).astype(np.float32).to_numpy()


def load_exf2021_stateless(csv_root: str) -> pd.DataFrame:
    """
    Loads all 16 stateless CSV files from CIC-Bell-DNS-EXF-2021 ZIP archives,
    sanitizes shortcut columns, and returns a single clean DataFrame.
    """
    zip_paths = sorted(glob.glob(os.path.join(csv_root, "**", "*.zip"), recursive=True))
    frames = []
    for zf_path in zip_paths:
        with zipfile.ZipFile(zf_path, "r") as zf:
            for member in sorted(zf.namelist()):
                if not member.endswith(".csv") or "stateless" not in member.lower():
                    continue
                df = pd.read_csv(zf.open(member), low_memory=False)
                label, regime, payload_type, cap_id = _parse_capture_meta(member)

                # Preserve chronological row order within capture, then drop raw timestamp/sld/subdomain
                if "timestamp" in df.columns:
                    df["_ts"] = pd.to_datetime(df["timestamp"], errors="coerce")
                    df = df.sort_values("_ts", kind="mergesort").reset_index(drop=True)

                # Convert longest_word string token to numeric character length
                if "longest_word" in df.columns:
                    lw = df["longest_word"].fillna("").astype(str)
                    df["longest_word_len"] = np.where(
                        lw.isin(["", "nan", "None"]), 0, lw.str.len()
                    ).astype(np.float32)
                else:
                    df["longest_word_len"] = np.float32(0.0)

                out = pd.DataFrame(index=df.index)
                for col in STATELESS_FEATURE_COLS:
                    out[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(np.float32)

                out["label"] = np.int8(label)
                out["regime"] = regime
                out["payload_type"] = payload_type
                out["capture_id"] = cap_id
                out["chrono_rank"] = np.int16(CAPTURE_CHRONO_ORDER.get(cap_id, 99))
                out["row_idx_in_cap"] = np.arange(len(out), dtype=np.int32)
                frames.append(out)

    full = pd.concat(frames, ignore_index=True)
    full = full.sort_values(["chrono_rank", "row_idx_in_cap"], kind="mergesort").reset_index(drop=True)
    return full


def load_exf2021_stateful(csv_root: str) -> pd.DataFrame:
    """
    Loads all 16 stateful CSV files from CIC-Bell-DNS-EXF-2021 ZIP archives,
    drops raw `rr`, converts stringified collection columns to pure numeric cardinalities,
    and returns a single clean DataFrame.
    """
    zip_paths = sorted(glob.glob(os.path.join(csv_root, "**", "*.zip"), recursive=True))
    collection_cols = {
        "rr_type",
        "distinct_ip",
        "unique_country",
        "unique_asn",
        "distinct_domains",
        "unique_ttl",
    }
    frames = []
    for zf_path in zip_paths:
        with zipfile.ZipFile(zf_path, "r") as zf:
            for member in sorted(zf.namelist()):
                if not member.endswith(".csv") or "stateful" not in member.lower():
                    continue
                df = pd.read_csv(zf.open(member), low_memory=False)
                label, regime, payload_type, cap_id = _parse_capture_meta(member)

                out = pd.DataFrame(index=df.index)
                for col in STATEFUL_FEATURE_COLS:
                    if col in collection_cols:
                        out[col] = _count_collection_cardinality(df[col])
                    elif col == "reverse_dns":
                        out[col] = _encode_reverse_dns(df[col])
                    else:
                        out[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(np.float32)

                out["label"] = np.int8(label)
                out["regime"] = regime
                out["payload_type"] = payload_type
                out["capture_id"] = cap_id
                out["chrono_rank"] = np.int16(CAPTURE_CHRONO_ORDER.get(cap_id, 99))
                out["row_idx_in_cap"] = np.arange(len(out), dtype=np.int32)
                frames.append(out)

    full = pd.concat(frames, ignore_index=True)
    full = full.sort_values(["chrono_rank", "row_idx_in_cap"], kind="mergesort").reset_index(drop=True)
    return full


def load_unified_loto_dataset(path: str) -> pd.DataFrame:
    """
    Loads Person 1's 18-column unified LOTO dataset (.parquet or .csv) and verifies the Data Contract.
    """
    if path.lower().endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)

    required = set(UNIFIED_15_FEATURE_COLS) | {"label", "tool_name", "source_file"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Unified LOTO dataset is missing required Data Contract columns: {sorted(missing)}")

    # Sanitize numeric feature columns (replace inf/NaN with 0)
    for col in UNIFIED_15_FEATURE_COLS:
        vals = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
        df[col] = vals.astype(np.float32)

    df["label"] = df["label"].astype(np.int8)
    df["tool_name"] = df["tool_name"].astype(str)
    df["source_file"] = df["source_file"].astype(str)
    return df
