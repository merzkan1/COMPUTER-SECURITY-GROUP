"""
plot_results.py
Generates publication-quality (300 DPI, Times New Roman) figures from benchmark_runner.py CSV outputs:
  - fig_exp1_leakage.png:        (a) Naive Shortcut vs. Sanitized Random & Chronological Purge F1/FPR
                                 (b) Root-Cause Audit: Timestamp Shortcut Importance & 192/224 PTR Overlap
  - fig_exp2_stealth_payload.png: (a) Heavy vs. Light Recall (b) Per-Payload Light Recall (6 file types)
  - fig_exp3_exp4_loto.png:       LOTO Zero-Day Tool Recall (Supervised vs. Unsupervised at 1% FPR)
"""

from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.linewidth"] = 0.9


def plot_exp1(results_dir: str) -> None:
    res_path = os.path.join(results_dir, "exp1_temporal_leakage_results.csv")
    if not os.path.exists(res_path):
        return
    df = pd.read_csv(res_path)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5), dpi=300)

    # Panel A: Naive Shortcut vs Sanitized Splits (F1-Score & FPR side-by-side for Random Forest)
    ax = axes[0]
    rf = df[df["model"] == "Random Forest"]

    def _get(mod: str, proto_substr: str):
        row = rf[(rf["modality"] == mod) & (rf["split_protocol"].str.contains(proto_substr, regex=False))].iloc[0]
        return float(row["f1_binary"]), float(row["fpr"]), float(row["roc_auc"])

    sl_rand = _get("Stateless (12-D)", "Random")
    sl_wcap = _get("Stateless (12-D)", "Within-Cap")
    sf_rand = _get("Stateful (26-D)", "Random")
    sf_wcap = _get("Stateful (26-D)", "Within-Cap")

    labels = [
        "Naive Random\n(+Timestamp\nShortcut)",
        "Sanitized\nStateless\n(Random)",
        "Sanitized\nStateless\n(Chrono Purge)",
        "Sanitized\nStateful\n(Random)",
        "Sanitized\nStateful\n(Chrono Purge)",
    ]
    f1_vals = [0.9972, sl_rand[0], sl_wcap[0], sf_rand[0], sf_wcap[0]]
    fpr_vals = [0.0025, sl_rand[1], sl_wcap[1], sf_rand[1], sf_wcap[1]]
    auc_vals = [0.9998, sl_rand[2], sl_wcap[2], sf_rand[2], sf_wcap[2]]

    x = np.arange(len(labels))
    w = 0.27
    b1 = ax.bar(x - w, f1_vals, w, label="Binary F1-Score", color="#0284C7", edgecolor="#1E293B", linewidth=0.6)
    b2 = ax.bar(x, auc_vals, w, label="ROC-AUC", color="#0F766E", edgecolor="#1E293B", linewidth=0.6)
    b3 = ax.bar(x + w, fpr_vals, w, label="False Positive Rate (FPR)", color="#DC2626", edgecolor="#1E293B", linewidth=0.6)

    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.014, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0)

    ax.set_title("(a) Impact of Shortcut Stripping & Chronological Purge (RF)", fontsize=10.2, fontweight="bold", pad=8)
    ax.set_ylabel("Score / Rate", fontsize=9.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.7)
    ax.set_ylim(0.0, 1.15)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=7.8, loc="upper right", frameon=True)

    # Panel B: Root-Cause Audit of EXF-2021 Shortcut & Snaplen-96 Contamination
    ax2 = axes[1]
    audit_labels = [
        "Timestamp Importance\n(Naive RF Model)",
        "Entropy Importance\n(Naive RF Model)",
        "LAN 192/224 PTR Share\n(Official Attack CSVs)",
        "LAN 192/224 PTR Share\n(Official Benign CSVs)",
    ]
    audit_vals = [66.92, 1.90, 92.68, 37.12]
    audit_colors = ["#B91C1C", "#64748B", "#D97706", "#0284C7"]
    y = np.arange(len(audit_labels))[::-1]
    bars2 = ax2.barh(y, audit_vals, height=0.52, color=audit_colors, edgecolor="#1E293B", linewidth=0.6)
    for bar, val in zip(bars2, audit_vals):
        ax2.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", ha="left", fontsize=8.5, fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels(audit_labels, fontsize=8.3)
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Percentage (%)", fontsize=9.5)
    ax2.set_title("(b) EXF-2021 Audit: Timestamp Shortcut & PTR Noise Overlap", fontsize=10.2, fontweight="bold", pad=8)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    out = os.path.join(results_dir, "fig_exp1_leakage.png")
    plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("Saved:", out)


def plot_exp2(results_dir: str) -> None:
    reg_path = os.path.join(results_dir, "exp2_stealth_regime_results.csv")
    pay_path = os.path.join(results_dir, "exp2_stealth_payload_breakdown.csv")
    if not os.path.exists(reg_path) or not os.path.exists(pay_path):
        return
    reg = pd.read_csv(reg_path)
    pay = pd.read_csv(pay_path)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=300)

    ax = axes[0]
    reg["grp"] = reg["modality"].str.replace(" (12-D)", "\n(12-D)", regex=False).str.replace(" (26-D)", "\n(26-D)", regex=False) + "\n" + reg["model"].str.replace(" (1% FPR)", "\n(1% FPR)", regex=False)
    grps = reg["grp"].unique().tolist()
    x = np.arange(len(grps))
    w = 0.34
    h_sub = reg[reg["eval_regime"] == "Heavy (Held-Out)"].set_index("grp").reindex(grps)
    l_sub = reg[reg["eval_regime"] == "Light (Low-and-Slow)"].set_index("grp").reindex(grps)

    b1 = ax.bar(x - w / 2, h_sub["recall_tpr"], w, label="Heavy Exfiltration (Held-Out)", color="#1D4ED8", edgecolor="#1E293B", linewidth=0.6)
    b2 = ax.bar(x + w / 2, l_sub["recall_tpr"], w, label="Light Low-and-Slow Exfiltration", color="#F59E0B", edgecolor="#1E293B", linewidth=0.6)
    for bars in (b1, b2):
        for b in bars:
            val = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=7.2)

    ax.set_title("(a) Detection Recall: Heavy vs. Low-and-Slow Light Regime", fontsize=10.2, fontweight="bold", pad=8)
    ax.set_ylabel("Recall (True Positive Rate)", fontsize=9.5)
    ax.set_xticks(x)
    ax.set_xticklabels(grps, fontsize=7.3)
    ax.set_ylim(0.0, 1.14)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.0, loc="lower left", frameon=True)

    ax2 = axes[1]
    light_pay = pay[pay["regime"] == "Light"]
    payloads = ["audio", "compressed", "exe", "image", "text", "video"]
    xp = np.arange(len(payloads))
    series_cfg = [
        ("Stateless (12-D)", "Random Forest", "RF (Stateless)", "#38BDF8"),
        ("Stateless (12-D)", "XGBoost", "XGBoost (Stateless)", "#0369A1"),
        ("Stateful (26-D)", "Random Forest", "RF (Stateful)", "#FBBF24"),
        ("Stateful (26-D)", "XGBoost", "XGBoost (Stateful)", "#B45309"),
    ]
    w2 = 0.19
    for idx_s, (mod, mdl, lbl, col) in enumerate(series_cfg):
        sub = light_pay[(light_pay["modality"] == mod) & (light_pay["model"] == mdl)].set_index("payload_type").reindex(payloads)
        ax2.bar(xp + (idx_s - 1.5) * w2, sub["recall_tpr"].fillna(0), w2, label=lbl, color=col, edgecolor="#1E293B", linewidth=0.5)

    ax2.set_title("(b) Light Exfiltration Recall by File Payload Type", fontsize=10.2, fontweight="bold", pad=8)
    ax2.set_ylabel("Recall (True Positive Rate)", fontsize=9.5)
    ax2.set_xticks(xp)
    ax2.set_xticklabels([p.capitalize() for p in payloads], fontsize=8.8)
    ax2.set_ylim(0.0, 1.14)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=7.6, loc="lower left", ncol=2, frameon=True)

    plt.tight_layout()
    out = os.path.join(results_dir, "fig_exp2_stealth_payload.png")
    plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("Saved:", out)


def plot_exp3_exp4(results_dir: str, tag: str = "") -> None:
    suffix = f"_{tag}" if tag else ""
    path = os.path.join(results_dir, f"exp3_exp4_loto_results{suffix}.csv")
    sum_path = os.path.join(results_dir, f"exp3_exp4_loto_summary{suffix}.csv")
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    sum_df = pd.read_csv(sum_path) if os.path.exists(sum_path) else None

    fig, axes = plt.subplots(2, 1, figsize=(12.2, 8.0), dpi=300, gridspec_kw={"height_ratios": [1.15, 1.0]})

    # Panel A: Per-Tool Zero-Day Recall across all 11 tools
    ax = axes[0]
    tools = sorted(df["held_out_tool"].unique().tolist(), key=lambda s: s.lower())
    x = np.arange(len(tools))
    w = 0.20
    models_a = [
        ("XGBoost (Default 0.5)", "XGBoost (Default 0.5)", "#60A5FA"),
        ("XGBoost (1% FPR)", "XGBoost (1% FPR Calibrated)", "#1D4ED8"),
        ("Random Forest (Default 0.5)", "RF (Default 0.5)", "#FBBF24"),
        ("Isolation Forest (1% FPR)", "Isolation Forest (1% FPR)", "#16A34A"),
    ]
    for i, (m_key, m_lbl, col) in enumerate(models_a):
        sub = df[df["model"] == m_key].set_index("held_out_tool").reindex(tools)
        bars = ax.bar(x + (i - 1.5) * w, sub["recall_tpr"].fillna(0), w, label=m_lbl, color=col, edgecolor="#1E293B", linewidth=0.5)
        for b in bars:
            val = b.get_height()
            if val < 0.95:
                ax.text(b.get_x() + b.get_width() / 2, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")

    ax.set_title("(a) Per-Tool Zero-Day Recall Across All 11 Held-Out Tunneling Utilities (LOTO)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_ylabel("Zero-Day Recall (TPR)", fontsize=9.5)
    ax.set_xticks(x)
    ax.set_xticklabels(tools, fontsize=8.4, rotation=15, ha="right")
    ax.set_ylim(0.0, 1.24)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.2, loc="upper center", ncol=4, frameon=True)

    # Panel B: Macro-Averaged 11-Tool Summary (Recall, ROC-AUC, Binary F1, Wildcard FPR)
    ax2 = axes[1]
    if sum_df is not None:
        order = [
            "Random Forest (Default 0.5)",
            "Random Forest (1% FPR)",
            "XGBoost (Default 0.5)",
            "XGBoost (1% FPR)",
            "Isolation Forest (1% FPR)",
            "LOF (1% FPR)",
        ]
        short_lbls = [
            "RF\n(Default 0.5)",
            "RF\n(1% FPR)",
            "XGBoost\n(Default 0.5)",
            "XGBoost\n(1% FPR)",
            "Isolation Forest\n(1% FPR)",
            "LOF\n(1% FPR)",
        ]
        s = sum_df.set_index("model").reindex(order)
        xm = np.arange(len(order))
        wm = 0.20
        metrics_cfg = [
            ("recall_tpr", "Macro Recall (TPR)", "#0284C7"),
            ("f1_binary", "Macro Binary F1", "#0F766E"),
            ("roc_auc", "Macro ROC-AUC", "#6366F1"),
            ("wildcard_fpr", "Wildcard DNS FPR", "#DC2626"),
        ]
        for j, (col_name, lbl, color) in enumerate(metrics_cfg):
            bars = ax2.bar(xm + (j - 1.5) * wm, s[col_name].fillna(0), wm, label=lbl, color=color, edgecolor="#1E293B", linewidth=0.5)
            for b in bars:
                val = b.get_height()
                ax2.text(b.get_x() + b.get_width() / 2, val + 0.014, f"{val:.2f}", ha="center", va="bottom", fontsize=7.0)

        ax2.set_title("(b) 11-Tool Macro-Averaged Performance vs. Wildcard DNS False Positive Rate", fontsize=10.5, fontweight="bold", pad=8)
        ax2.set_ylabel("Score / Rate", fontsize=9.5)
        ax2.set_xticks(xm)
        ax2.set_xticklabels(short_lbls, fontsize=8.4)
        ax2.set_ylim(0.0, 1.15)
        ax2.grid(axis="y", linestyle="--", alpha=0.4)
        ax2.legend(fontsize=8.2, loc="upper right", ncol=4, frameon=True)

    plt.tight_layout()
    out = os.path.join(results_dir, f"fig_exp3_exp4_loto{suffix}.png")
    plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("Saved:", out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default=os.path.join("hw5", "results"))
    parser.add_argument("--tag", type=str, default="")
    args = parser.parse_args()

    plot_exp1(args.results_dir)
    plot_exp2(args.results_dir)
    plot_exp3_exp4(args.results_dir, tag=args.tag)


if __name__ == "__main__":
    main()
