# Machine Learning-Based DNS Tunneling and C2 Communication Detection

**A Leakage-Aware and Cross-Tool Generalization Study**  
Department of Computer Engineering, Eskişehir Osmangazi University (ESOGU) — Computer Security (Group 11)

---

## Overview

This repository contains the end-to-end network ingestion, feature extraction, and machine learning benchmarking codebase for evaluating lightweight plaintext DNS covert channel detectors under two operational stress tests:

1. **Temporal & Shortcut Leakage Control (`Exp-1`, `Exp-2`):** Audits `CIC-Bell-DNS-EXF-2021` (1,019,316 pre-extracted CSV rows + 18 raw PCAPs) and compares naive timestamp-retained random splits against sanitized random, within-capture chronological (100-packet purge buffer), and capture-isolated splits across Heavy and Light exfiltration regimes.
2. **Plain-DNS Cross-Tool Generalization (`Exp-3`, `Exp-4`):** Extracts a unified 15-feature lexical and 50-packet sliding-window representation across **123 deduplicated raw PCAP/PCAPNG captures** (**2,339,304 DNS queries** spanning `normal`, Cloudflare `wildcard`, and **11 tunneling utilities** from `DNS-Tunnel-Datasets` and `CIC-Bell-DNS-EXF-2021`) and runs 11-fold **Leave-One-Tool-Out (LOTO)** benchmarks comparing supervised tree ensembles (**Random Forest**, **XGBoost**) against benign-only unsupervised anomaly detectors (**Isolation Forest**, **Local Outlier Factor**).

---

## Key Empirical Highlights

| Experiment | Main Finding |
| :--- | :--- |
| **EXF-2021 Forensic Audit** | All 18 EXF-2021 PCAPs were captured with `tcpdump -s 96` (`snaplen = 96`), truncating 306-byte `DNSExfiltrator` queries so UNB's official CSV extractor dropped them—leaving **92.7%** local-LAN `192/224` PTR background traffic in official Attack CSVs. |
| **Exp-1 (Shortcut & Leakage)** | Retaining `timestamp` yields **99.78%** accuracy (`F1 = 0.9972`, `FPR = 0.25%`) with `timestamp` taking **66.9%** of RF importance vs. **1.9%** for entropy. Stripping shortcuts drops Stateless Random F1 to **0.7594** (`FPR = 40.26%`) and Chronological Purge F1 to **0.7282** (`FPR = 47.41%`). |
| **Exp-2 (Heavy vs. Light)** | On Stateful EXF-2021 features, moving from Heavy to Light low-and-slow captures increases supervised FNR roughly 4× (`0.65% → 2.83%` RF; `0.64% → 2.62%` XGBoost), with `audio` exfiltration showing the lowest Light recall (`96.1%–96.5%`). |
| **Exp-3 & Exp-4 (11-Tool LOTO)** | At default `0.5` cutoff, supervised Recall drops on `tuns` (`38.0%` XGB / `46.9%` RF) and `CobaltStrike` (`89.3%`). Benign `1% FPR` threshold calibration lifts **XGBoost** to **99.98%** 11-tool macro Recall, **0.9818** F1, **0.47%** overall FPR (**1.19%** Wildcard FPR), and **0.63 ms / 1,000 queries** on CPU—outperforming `Isolation Forest` (`64.79%` Recall, `20.79%` Wildcard FPR) and `LOF` (`0.98%` Recall, `43.45 ms/1k`). |

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── DATA_CONTRACT_PERSON1_TO_PERSON2.md   # Shared 18-column Parquet schema between network & ML modules
├── CS_HW5_G11.pdf                        # Final project report (optional)
├── src/
│   ├── __init__.py
│   ├── dataset_ingestor.py               # PCAP/PCAPNG streaming reader, deduplication, snaplen=96 recovery
│   ├── feature_engine.py                 # Unified 15-feature + 50-pkt sliding-window Parquet extractor
│   ├── exf2021_loader.py                 # EXF-2021 CSV sanitizer & vectorized cardinality encoder
│   ├── leakage_splitters.py              # Random, Chrono Purge (100-pkt), Capture-Isolated, & LOTO splitters
│   ├── models.py                         # RF, XGBoost, Isolation Forest, LOF + 1% FPR calibration & metrics
│   ├── benchmark_runner.py               # Main CLI runner for Experiments 1–4 (SEED=42)
│   ├── plot_results.py                   # 300-DPI figure generator (Figures 2, 3, and 4)
│   └── generate_mock_loto.py             # Generates synthetic 18-column fixture for dataset-free dry runs
└── results/
    ├── exp1_temporal_leakage_results.csv
    ├── exp1_stateful_autocorrelation.csv
    ├── exp1_feature_importances.csv
    ├── exp2_stealth_regime_results.csv
    ├── exp2_stealth_payload_breakdown.csv
    ├── exp3_exp4_loto_results.csv
    ├── exp3_exp4_loto_summary.csv
    ├── fig_exp1_leakage.png
    ├── fig_exp2_stealth_payload.png
    └── fig_exp3_exp4_loto.png
```

---

## Datasets (Not Included in Repository)

Due to GitHub file size limits, raw datasets and generated `.parquet` caches are excluded via `.gitignore`. Download the two public benchmarks from their official sources:

1. **CIC-Bell-DNS-EXF-2021:** [Canadian Institute for Cybersecurity (UNB)](https://www.unb.ca/cic/datasets/dns-exf-2021.html)
2. **DNS-Tunnel-Datasets (GraphTunnel):** [ggyggy666/DNS-Tunnel-Datasets](https://github.com/ggyggy666/DNS-Tunnel-Datasets)

---

## Setup & Reproduction

```bash
# 1. Install dependencies (Python 3.11+)
pip install -r requirements.txt

# 2. Run Experiments 1 & 2 on CIC-Bell-DNS-EXF-2021 CSV ZIP archives
python src/benchmark_runner.py --exp 1 2 --cic-csv-root <path_to_CIC_CSV_folder> --out-dir results

# 3. Extract unified 15-feature Parquet (2.34M queries) from raw PCAPs (DNS-Tunnel-Datasets + CIC PCAPs)
python src/feature_engine.py --help

# 4. Run Experiments 3 & 4 (11-tool LOTO + Supervised vs. Unsupervised)
python src/benchmark_runner.py --exp 3 4 --loto-data data_processed/unified_loto_15f.parquet --out-dir results

# 5. Regenerate all publication figures (300 DPI)
python src/plot_results.py --results-dir results
```

### Quick Pipeline Dry Run (Without Downloading Datasets)

```bash
python src/generate_mock_loto.py
python src/benchmark_runner.py --exp 3 4 --loto-data data_processed/mock_unified_loto_15f.parquet --tag mock
```

---

## Authors (Group 11)

- **Ömer Özkan**
- **Yusuf Özgöçmen**
- **Süleyman Efe Polat**
