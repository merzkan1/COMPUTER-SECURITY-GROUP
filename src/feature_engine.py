"""
feature_engine.py — Person 1 (Network & Data Engineering)

Computes the exact 18-column Data Contract schema (`unified_loto_15f.parquet`):
  15 Unified Cross-Tool Features (Table 2):
    1.  qname_len                 (int32)
    2.  sub_len                   (int32)
    3.  label_cnt                 (int32)
    4.  max_label_len             (int32)
    5.  avg_label_len             (float32)
    6.  upper_ratio               (float32)
    7.  lower_ratio               (float32)
    8.  digit_ratio               (float32)
    9.  special_ratio             (float32)
    10. shannon_entropy           (float32)
    11. qtype_id                  (int32)
    12. win_qps_rate              (float32)
    13. win_unique_qname_ratio    (float32)
    14. win_txt_null_cname_ratio  (float32)
    15. win_iat_mean              (float32)
  3 Label & Metadata Columns (NOT used as ML features):
    16. label                     (int8)   -> 0 (benign/wildcard), 1 (attack)
    17. tool_name                 (string) -> canonical tool name
    18. source_file               (string) -> capture basename

Also provides:
  - Strict Data Contract validation (schema, dtypes, no NaN/inf, no shortcuts).
  - Lag-1 autocorrelation & Wildcard DNS statistics for Person 1's report.
  - CLI for generating `sample_unified_15f.parquet`, `unified_loto_15f.parquet`,
    clean EXF-2021 Parquet tables, and report JSON/Markdown summaries.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time
from collections import Counter, deque
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from src.network.dataset_ingestor import (
    ParsedDnsQuery,
    PcapParseStats,
    PcapSource,
    discover_pcap_sources,
    load_and_clean_cic_csvs,
    parse_pcap_dns_queries,
    select_sample_sources,
)

# Exact Data Contract column ordering
FEATURE_COLUMNS: List[str] = [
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

META_COLUMNS: List[str] = ["label", "tool_name", "source_file"]
ALL_CONTRACT_COLUMNS: List[str] = FEATURE_COLUMNS + META_COLUMNS

ALLOWED_TOOL_NAMES = {
    "normal",
    "wildcard",
    "dnscat2",
    "iodine",
    "dnspot",
    "DNS-shell",
    "tuns",
    "CobaltStrike",
    "dns2tcp",
    "tcp-over-dns",
    "ozymandns",
    "AndIodine",
    "DNSExfiltrator",
}

FORBIDDEN_SHORTCUT_COLUMNS = {"timestamp", "src_ip", "dst_ip", "qname", "sld", "subdomain", "rr"}

# DNS record types tracked by win_txt_null_cname_ratio: TXT=16, NULL=10, CNAME=5
_TNC_QTYPES = frozenset({5, 10, 16})

# PyArrow schema locking exact dtypes across streaming row groups
UNIFIED_ARROW_SCHEMA = pa.schema([
    ("qname_len", pa.int32()),
    ("sub_len", pa.int32()),
    ("label_cnt", pa.int32()),
    ("max_label_len", pa.int32()),
    ("avg_label_len", pa.float32()),
    ("upper_ratio", pa.float32()),
    ("lower_ratio", pa.float32()),
    ("digit_ratio", pa.float32()),
    ("special_ratio", pa.float32()),
    ("shannon_entropy", pa.float32()),
    ("qtype_id", pa.int32()),
    ("win_qps_rate", pa.float32()),
    ("win_unique_qname_ratio", pa.float32()),
    ("win_txt_null_cname_ratio", pa.float32()),
    ("win_iat_mean", pa.float32()),
    ("label", pa.int8()),
    ("tool_name", pa.string()),
    ("source_file", pa.string()),
])


def shannon_entropy(text: str) -> float:
    """First-order Shannon entropy H(q) = -sum p(c_i) log2 p(c_i)."""
    n = len(text)
    if n <= 1:
        return 0.0
    counts = Counter(text)
    ent = 0.0
    inv_n = 1.0 / n
    log2 = math.log2
    for c in counts.values():
        p = c * inv_n
        ent -= p * log2(p)
    return ent


def extract_features_for_capture(
    queries: Sequence[ParsedDnsQuery],
    source: PcapSource,
    window_size: int = 50,
) -> pd.DataFrame:
    """
    Compute the 18-column unified DataFrame for a single chronologically
    ordered PCAP capture using an O(1)-amortized 50-packet sliding window.
    """
    n = len(queries)
    if n == 0:
        return pd.DataFrame(columns=ALL_CONTRACT_COLUMNS)

    qname_len_arr = np.empty(n, dtype=np.int32)
    sub_len_arr = np.empty(n, dtype=np.int32)
    label_cnt_arr = np.empty(n, dtype=np.int32)
    max_label_len_arr = np.empty(n, dtype=np.int32)
    avg_label_len_arr = np.empty(n, dtype=np.float32)
    upper_ratio_arr = np.empty(n, dtype=np.float32)
    lower_ratio_arr = np.empty(n, dtype=np.float32)
    digit_ratio_arr = np.empty(n, dtype=np.float32)
    special_ratio_arr = np.empty(n, dtype=np.float32)
    entropy_arr = np.empty(n, dtype=np.float32)
    qtype_id_arr = np.empty(n, dtype=np.int32)

    win_qps_arr = np.empty(n, dtype=np.float32)
    win_uniq_arr = np.empty(n, dtype=np.float32)
    win_tnc_arr = np.empty(n, dtype=np.float32)
    win_iat_arr = np.empty(n, dtype=np.float32)

    # O(1) sliding-window state
    win_ts: deque[float] = deque()
    win_qnames: deque[str] = deque()
    win_tnc_flags: deque[int] = deque()
    qname_freq: Dict[str, int] = {}
    tnc_running = 0

    for i, q in enumerate(queries):
        qn = q.qname
        text_len = len(qn)

        # --- Lexical structure (complete vs. snaplen=96 truncated) ---
        if not q.is_truncated:
            q_len = text_len
            l_cnt = len(q.labels)
            if l_cnt > 2:
                # Subdomain = everything before last 2 labels (SLD.TLD)
                sub_str = ".".join(q.labels[:-2])
                s_len = len(sub_str)
            else:
                s_len = 0
            max_ll = max(len(lbl) for lbl in q.labels) if l_cnt else 0
            avg_ll = (sum(len(lbl) for lbl in q.labels) / l_cnt) if l_cnt else 0.0
        else:
            # Recover real query length from original UDP length / orig_len
            # UDP(8) + DNS_HDR(12) + lead_len(1) + root_zero(1) + QTYPE(2) + QCLASS(2) = 26
            edns_bytes = 11 if q.arcount > 0 else 0
            est_from_udp = q.udp_len - 26 - edns_bytes
            q_len = max(text_len, min(253, est_from_udp))
            # Base domain (SLD.TLD) ~ 15 chars on average; ensure non-negative
            s_len = max(0, q_len - 15) if q_len > 15 else 0
            # Wire-format label length prefix is already captured inside snaplen=96!
            max_ll = max(q.declared_label_lens) if q.declared_label_lens else text_len
            remaining = max(0, q_len - text_len)
            extra_labels = math.ceil(remaining / 63.0) + 2 if remaining > 0 else 0
            l_cnt = max(len(q.labels), len(q.labels) + extra_labels)
            avg_ll = max(0.0, (q_len - (l_cnt - 1)) / l_cnt) if l_cnt else 0.0

        # --- Character ratios & Shannon entropy (computed on readable string) ---
        if text_len > 0:
            upper_c = 0
            lower_c = 0
            digit_c = 0
            for ch in qn:
                if "A" <= ch <= "Z":
                    upper_c += 1
                elif "a" <= ch <= "z":
                    lower_c += 1
                elif "0" <= ch <= "9":
                    digit_c += 1
            special_c = text_len - upper_c - lower_c - digit_c
            inv_len = 1.0 / text_len
            u_rat = upper_c * inv_len
            l_rat = lower_c * inv_len
            d_rat = digit_c * inv_len
            sp_rat = special_c * inv_len
            ent = shannon_entropy(qn)
        else:
            u_rat = l_rat = d_rat = sp_rat = ent = 0.0

        qname_len_arr[i] = q_len
        sub_len_arr[i] = s_len
        label_cnt_arr[i] = l_cnt
        max_label_len_arr[i] = max_ll
        avg_label_len_arr[i] = avg_ll
        upper_ratio_arr[i] = u_rat
        lower_ratio_arr[i] = l_rat
        digit_ratio_arr[i] = d_rat
        special_ratio_arr[i] = sp_rat
        entropy_arr[i] = ent
        qtype_id_arr[i] = q.qtype_id

        # --- 50-packet sliding window update (O(1)) ---
        if len(win_ts) == window_size:
            win_ts.popleft()
            old_qn = win_qnames.popleft()
            cnt = qname_freq[old_qn] - 1
            if cnt == 0:
                del qname_freq[old_qn]
            else:
                qname_freq[old_qn] = cnt
            tnc_running -= win_tnc_flags.popleft()

        win_ts.append(q.timestamp)
        win_qnames.append(qn)
        qname_freq[qn] = qname_freq.get(qn, 0) + 1
        is_tnc = 1 if q.qtype_id in _TNC_QTYPES else 0
        win_tnc_flags.append(is_tnc)
        tnc_running += is_tnc

        w_len = len(win_ts)
        dt = win_ts[-1] - win_ts[0]
        if w_len >= 2 and dt > 1e-6:
            qps = w_len / dt
            iat = dt / (w_len - 1)
        else:
            qps = 0.0
            iat = 0.0

        win_qps_arr[i] = qps
        win_uniq_arr[i] = len(qname_freq) / w_len
        win_tnc_arr[i] = tnc_running / w_len
        win_iat_arr[i] = iat

    df = pd.DataFrame({
        "qname_len": qname_len_arr,
        "sub_len": sub_len_arr,
        "label_cnt": label_cnt_arr,
        "max_label_len": max_label_len_arr,
        "avg_label_len": avg_label_len_arr,
        "upper_ratio": upper_ratio_arr,
        "lower_ratio": lower_ratio_arr,
        "digit_ratio": digit_ratio_arr,
        "special_ratio": special_ratio_arr,
        "shannon_entropy": entropy_arr,
        "qtype_id": qtype_id_arr,
        "win_qps_rate": win_qps_arr,
        "win_unique_qname_ratio": win_uniq_arr,
        "win_txt_null_cname_ratio": win_tnc_arr,
        "win_iat_mean": win_iat_arr,
        "label": np.full(n, source.label, dtype=np.int8),
        "tool_name": source.tool_name,
        "source_file": source.source_file,
    })

    # Final NaN / inf sanitization guard
    for col in FEATURE_COLUMNS:
        if df[col].dtype.kind == "f":
            vals = df[col].to_numpy(copy=False)
            bad = ~np.isfinite(vals)
            if bad.any():
                vals[bad] = 0.0

    return df


def build_unified_parquet(
    sources: Sequence[PcapSource],
    output_path: pathlib.Path,
    max_queries_per_file: Optional[int] = None,
    window_size: int = 50,
) -> List[PcapParseStats]:
    """
    Stream-process all given PCAP sources and write a single Data-Contract-compliant
    Parquet file without holding the entire dataset in RAM.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    all_stats: List[PcapParseStats] = []
    writer: Optional[pq.ParquetWriter] = None

    try:
        for src in tqdm(sources, desc=f"Extracting -> {output_path.name}", unit="pcap"):
            queries, st = parse_pcap_dns_queries(src, max_queries=max_queries_per_file)
            all_stats.append(st)
            if not queries:
                continue
            df_chunk = extract_features_for_capture(queries, src, window_size=window_size)
            table = pa.Table.from_pandas(df_chunk, schema=UNIFIED_ARROW_SCHEMA, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(output_path, UNIFIED_ARROW_SCHEMA, compression="snappy")
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()

    return all_stats


def validate_data_contract(parquet_path: pathlib.Path) -> Dict[str, object]:
    """Verify every single rule in DATA_CONTRACT_PERSON1_TO_PERSON2.md."""
    df = pd.read_parquet(parquet_path)
    errors: List[str] = []

    if list(df.columns) != ALL_CONTRACT_COLUMNS:
        errors.append(f"Column mismatch: got {list(df.columns)}")

    bad_shortcuts = FORBIDDEN_SHORTCUT_COLUMNS.intersection(df.columns)
    if bad_shortcuts:
        errors.append(f"Forbidden shortcut columns present: {bad_shortcuts}")

    nan_counts = {c: int(df[c].isna().sum()) for c in ALL_CONTRACT_COLUMNS if df[c].isna().any()}
    if nan_counts:
        errors.append(f"NaN values found: {nan_counts}")

    inf_counts = {}
    for c in FEATURE_COLUMNS:
        if df[c].dtype.kind == "f":
            infs = int(np.isinf(df[c].to_numpy()).sum())
            if infs > 0:
                inf_counts[c] = infs
    if inf_counts:
        errors.append(f"Inf values found: {inf_counts}")

    bad_labels = set(df["label"].unique()) - {0, 1}
    if bad_labels:
        errors.append(f"Invalid label values: {bad_labels}")

    unknown_tools = set(df["tool_name"].unique()) - ALLOWED_TOOL_NAMES
    if unknown_tools:
        errors.append(f"Unallowed tool_name values: {unknown_tools}")

    missing_tools = ALLOWED_TOOL_NAMES - set(df["tool_name"].unique())

    # Ratio bounds check [0.0, 1.0]
    ratio_cols = [
        "upper_ratio", "lower_ratio", "digit_ratio", "special_ratio",
        "win_unique_qname_ratio", "win_txt_null_cname_ratio",
    ]
    out_of_bounds = {}
    for rc in ratio_cols:
        mn, mx = float(df[rc].min()), float(df[rc].max())
        if mn < -1e-5 or mx > 1.00001:
            out_of_bounds[rc] = (mn, mx)
    if out_of_bounds:
        errors.append(f"Ratio columns out of [0,1]: {out_of_bounds}")

    report = {
        "file": str(parquet_path),
        "size_mb": round(parquet_path.stat().st_size / (1024 * 1024), 2),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "label_counts": {int(k): int(v) for k, v in df["label"].value_counts().items()},
        "tool_counts": {str(k): int(v) for k, v in df["tool_name"].value_counts().items()},
        "unique_source_files": int(df["source_file"].nunique()),
        "missing_tools": sorted(missing_tools),
        "passed": len(errors) == 0,
        "errors": errors,
    }
    return report


def compute_lag1_autocorrelation(df_stateful: pd.DataFrame) -> Dict[str, float]:
    """
    Compute mean lag-1 autocorrelation across capture files for CIC-Bell-DNS-EXF-2021
    stateful sliding-window features (validates need for 100-pkt purge buffer).
    """
    numeric_cols = [
        c for c in df_stateful.columns
        if c not in ("label", "regime", "payload_type", "source_file")
    ]
    per_col_vals: Dict[str, List[float]] = {c: [] for c in numeric_cols}

    for _src, grp in df_stateful.groupby("source_file", sort=False):
        if len(grp) < 10:
            continue
        for c in numeric_cols:
            s = grp[c]
            if s.std() > 1e-12:
                ac = s.autocorr(lag=1)
                if ac is not None and np.isfinite(ac):
                    per_col_vals[c].append(float(ac))

    result = {
        c: round(float(np.mean(vals)), 4)
        for c, vals in per_col_vals.items()
        if vals
    }
    return dict(sorted(result.items(), key=lambda kv: abs(kv[1]), reverse=True))


def compute_wildcard_vs_normal_vs_tunnel_stats(parquet_path: pathlib.Path) -> Dict[str, Dict[str, float]]:
    """
    Compare lexical & windowed feature distributions across normal, wildcard,
    and tunneling traffic (supports Person 1's Wildcard DNS noise analysis).
    """
    df = pd.read_parquet(parquet_path)
    groups = {
        "normal": df[df["tool_name"] == "normal"],
        "wildcard": df[df["tool_name"] == "wildcard"],
        "tunnel_all": df[df["label"] == 1],
    }
    metrics = [
        "qname_len",
        "sub_len",
        "label_cnt",
        "shannon_entropy",
        "win_unique_qname_ratio",
        "win_txt_null_cname_ratio",
        "win_qps_rate",
        "win_iat_mean",
    ]
    out: Dict[str, Dict[str, float]] = {}
    for gname, gdf in groups.items():
        if len(gdf) == 0:
            continue
        stats_d: Dict[str, float] = {"count": int(len(gdf))}
        for m in metrics:
            stats_d[f"{m}_mean"] = round(float(gdf[m].mean()), 4)
            stats_d[f"{m}_median"] = round(float(gdf[m].median()), 4)
            stats_d[f"{m}_p95"] = round(float(gdf[m].quantile(0.95)), 4)
        out[gname] = stats_d
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Person 1 DNS Feature Engineering Pipeline")
    parser.add_argument(
        "--mode",
        choices=["sample", "full", "csv-clean"],
        required=True,
        help="sample: ~5MB mock/sample for Person 2; full: all 123 deduplicated PCAPs; csv-clean: 36 CIC CSVs + lag-1 stats",
    )
    parser.add_argument("--dns-tunnel-dir", type=pathlib.Path, default=pathlib.Path("data_raw/DNS-Tunnel-Datasets"))
    parser.add_argument("--cic-pcap-dir", type=pathlib.Path, default=pathlib.Path("data_raw/CIC-Bell-DNS-EXF-2021/PCAP"))
    parser.add_argument("--cic-csv-dir", type=pathlib.Path, default=pathlib.Path("data_raw/CIC-Bell-DNS-EXF-2021/CSV"))
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("data_processed"))
    parser.add_argument("--reports-dir", type=pathlib.Path, default=pathlib.Path("reports"))
    parser.add_argument("--sample-max-per-file", type=int, default=8000)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if args.mode in ("sample", "full"):
        sources = discover_pcap_sources(args.dns_tunnel_dir, args.cic_pcap_dir)
        if args.mode == "sample":
            sources = select_sample_sources(sources)
            out_file = args.out_dir / "sample_unified_15f.parquet"
            max_q = args.sample_max_per_file
        else:
            out_file = args.out_dir / "unified_loto_15f.parquet"
            max_q = None

        print(f"[{args.mode.upper()}] Processing {len(sources)} PCAP sources -> {out_file}")
        parse_stats = build_unified_parquet(sources, out_file, max_queries_per_file=max_q)
        validation = validate_data_contract(out_file)
        wildcard_stats = compute_wildcard_vs_normal_vs_tunnel_stats(out_file)
        elapsed = round(time.perf_counter() - t0, 2)

        summary = {
            "mode": args.mode,
            "elapsed_sec": elapsed,
            "validation": validation,
            "wildcard_comparison": wildcard_stats,
            "per_file_stats": [st.__dict__ for st in parse_stats],
        }
        report_json = args.reports_dir / f"{args.mode}_pipeline_report.json"
        report_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print(f"\nDone in {elapsed}s! Validation passed={validation['passed']}")
        print(f"Rows: {validation['rows']:,} | Size: {validation['size_mb']} MB | Files: {validation['unique_source_files']}")
        print("Tool counts:", validation["tool_counts"])
        if validation["missing_tools"]:
            print("WARNING missing tools:", validation["missing_tools"])
        if validation["errors"]:
            print("ERRORS:", validation["errors"])
        print(f"Saved report -> {report_json}")

    elif args.mode == "csv-clean":
        print("[CSV-CLEAN] Loading and sanitizing 36 CIC-Bell-DNS-EXF-2021 CSVs...")
        df_sl, df_sf, csv_summary = load_and_clean_cic_csvs(args.cic_csv_dir)
        sl_out = args.out_dir / "exf2021_stateless_clean.parquet"
        sf_out = args.out_dir / "exf2021_stateful_clean.parquet"
        df_sl.to_parquet(sl_out, index=False, compression="snappy")
        df_sf.to_parquet(sf_out, index=False, compression="snappy")

        lag1_stateful = compute_lag1_autocorrelation(df_sf)
        lag1_stateless = compute_lag1_autocorrelation(df_sl)
        unified_path = args.out_dir / "unified_loto_15f.parquet"
        lag1_unified = {}
        if unified_path.is_file():
            df_u = pd.read_parquet(unified_path)
            lag1_unified = compute_lag1_autocorrelation(df_u.drop(columns=["tool_name"]))
        elapsed = round(time.perf_counter() - t0, 2)
        out_summary = {
            "elapsed_sec": elapsed,
            "csv_summary": csv_summary,
            "stateless_parquet_mb": round(sl_out.stat().st_size / (1024 * 1024), 2),
            "stateful_parquet_mb": round(sf_out.stat().st_size / (1024 * 1024), 2),
            "stateless_lag1_autocorrelation": lag1_stateless,
            "stateful_lag1_autocorrelation": lag1_stateful,
            "unified_15f_lag1_autocorrelation": lag1_unified,
        }
        report_json = args.reports_dir / "exf2021_csv_report.json"
        report_json.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
        print(f"\nDone in {elapsed}s! Stateless={len(df_sl):,} rows, Stateful={len(df_sf):,} rows")
        print("Top 8 EXF-2021 Stateless Lag-1 Autocorrelations:")
        for k, v in list(lag1_stateless.items())[:8]:
            print(f"  {k:24s}: {v:.4f}")
        print("Top 8 EXF-2021 Stateful Lag-1 Autocorrelations:")
        for k, v in list(lag1_stateful.items())[:8]:
            print(f"  {k:24s}: {v:.4f}")
        if lag1_unified:
            print("Top 8 Unified 15-Feature (50-pkt Sliding Window) Lag-1 Autocorrelations:")
            for k, v in list(lag1_unified.items())[:8]:
                print(f"  {k:24s}: {v:.4f}")
        print(f"Saved report -> {report_json}")


if __name__ == "__main__":
    main()
