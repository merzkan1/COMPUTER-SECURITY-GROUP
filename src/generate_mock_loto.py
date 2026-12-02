"""
generate_mock_loto.py
Generates a small synthetic 18-column Parquet file strictly conforming to
DATA_CONTRACT_PERSON1_TO_PERSON2.md so Person 2 can end-to-end test Exp-3 and Exp-4
before Person 1 delivers the real unified_loto_15f.parquet.
"""

from __future__ import annotations

import os
import sys
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from exf2021_loader import UNIFIED_15_FEATURE_COLS


def main() -> None:
    rng = np.random.default_rng(42)
    out_dir = os.path.join("hw5", "data_processed")
    os.makedirs(out_dir, exist_ok=True)

    # Distinct synthetic distributions per tool to mimic real cross-tool shift
    specs = [
        ("normal", 0, 3000, dict(qlen=22, slen=6, ent=3.1, txt=0.02, qps=4.0, uniq=0.35)),
        ("wildcard", 0, 1200, dict(qlen=48, slen=32, ent=3.5, txt=0.03, qps=8.0, uniq=0.75)),
        ("dnscat2", 1, 800, dict(qlen=95, slen=78, ent=4.4, txt=0.85, qps=18.0, uniq=0.96)),
        ("iodine", 1, 800, dict(qlen=145, slen=128, ent=5.1, txt=0.92, qps=35.0, uniq=0.98)),
        ("dns2tcp", 1, 800, dict(qlen=110, slen=92, ent=4.8, txt=0.80, qps=22.0, uniq=0.95)),
        ("CobaltStrike", 1, 800, dict(qlen=58, slen=40, ent=4.1, txt=0.15, qps=2.5, uniq=0.88)),
        ("AndIodine", 1, 800, dict(qlen=130, slen=112, ent=4.9, txt=0.70, qps=14.0, uniq=0.94)),
        ("DNSExfiltrator", 1, 800, dict(qlen=120, slen=102, ent=4.7, txt=0.65, qps=12.0, uniq=0.97)),
    ]

    frames = []
    for tool, label, n, p in specs:
        n_files = 6 if label == 0 else 2
        file_ids = [f"{tool}_sample_{i}.pcap" for i in range(n_files)]
        qlen = np.clip(rng.normal(p["qlen"], p["qlen"] * 0.2, n), 8, 250)
        slen = np.clip(rng.normal(p["slen"], max(2, p["slen"] * 0.25), n), 0, qlen - 4)
        lcnt = np.clip(rng.poisson(3 if label == 0 else 5, n), 2, 12)
        df = pd.DataFrame({
            "qname_len": qlen.astype(np.float32),
            "sub_len": slen.astype(np.float32),
            "label_cnt": lcnt.astype(np.int32),
            "max_label_len": np.clip(slen / np.maximum(1, lcnt - 2), 3, 63).astype(np.int32),
            "avg_label_len": np.clip(qlen / lcnt, 2, 50).astype(np.float32),
            "upper_ratio": np.clip(rng.normal(0.05 if label == 0 else 0.18, 0.05, n), 0, 1).astype(np.float32),
            "lower_ratio": np.clip(rng.normal(0.75 if label == 0 else 0.52, 0.08, n), 0, 1).astype(np.float32),
            "digit_ratio": np.clip(rng.normal(0.06 if label == 0 else 0.22, 0.06, n), 0, 1).astype(np.float32),
            "special_ratio": np.clip(rng.normal(0.14 if label == 0 else 0.08, 0.03, n), 0, 1).astype(np.float32),
            "shannon_entropy": np.clip(rng.normal(p["ent"], 0.35, n), 1.5, 6.0).astype(np.float32),
            "qtype_id": rng.choice([1, 28, 16, 10, 5], size=n, p=[0.6, 0.3, 0.05, 0.02, 0.03] if label == 0 else [0.15, 0.05, 0.45, 0.20, 0.15]).astype(np.int32),
            "win_qps_rate": np.clip(rng.normal(p["qps"], p["qps"] * 0.3, n), 0.1, 200).astype(np.float32),
            "win_unique_qname_ratio": np.clip(rng.normal(p["uniq"], 0.08, n), 0.05, 1.0).astype(np.float32),
            "win_txt_null_cname_ratio": np.clip(rng.normal(p["txt"], 0.10, n), 0.0, 1.0).astype(np.float32),
            "win_iat_mean": np.clip(1.0 / np.maximum(0.1, rng.normal(p["qps"], p["qps"] * 0.3, n)), 0.001, 10.0).astype(np.float32),
            "label": np.int8(label),
            "tool_name": tool,
            "source_file": rng.choice(file_ids, size=n),
        })
        frames.append(df)

    full = pd.concat(frames, ignore_index=True)
    assert list(full.columns[:15]) == UNIFIED_15_FEATURE_COLS
    out_path = os.path.join(out_dir, "mock_unified_loto_15f.parquet")
    full.to_parquet(out_path, index=False)
    print(f"Generated mock LOTO dataset: {out_path} | shape={full.shape}")


if __name__ == "__main__":
    main()
