"""Publication-grade Matplotlib figure generator for ChromaFM Phase 1 Feature Detection Benchmarks.

Reads `paper_benchmark_report.json` produced by `scripts/paper_benchmark_phase1.py` and saves
five 300-DPI multi-panel figures (colorblind-safe Okabe-Ito palette, clean Nature/Anal. Chem. style):
  1. `fig1_mtbls733_differential.png`  — MTBLS733 recall, split rate, log2FC parity & marker F1
  2. `fig2_real_qc_reproducibility.png`— Real-cohort QC CV ECDFs, matched-peak CV & completeness
  3. `fig3_pareto_ms2_and_c13.png`     — Clean feature yield vs DDA-MS2 recall Pareto & 13C recovery
  4. `fig4_dilution_and_nongaussian.png`— Non-Gaussian/isomer recovery & serial dilution accuracy
  5. `fig5_compute_efficiency.png`     — Wall-clock throughput (runs/min), peak RAM & zero-tuning
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TOOL_STYLE: dict[str, tuple[str, str, str]] = {
    # tool_key: (display_label, hex_color, linestyle)
    "chromafm_peak_gat": ("ChromaFM-Peak+GAT (GPU)", "#0072B2", "-"),
    "chromafm_peak_gat_cpu": ("ChromaFM-Peak+GAT (CPU)", "#56B4E9", "--"),
    "chromafm_peak": ("ChromaFM-Peak (no GAT)", "#009E73", "-."),
    "chromafm_physics": ("ChromaFM Physics", "#2A9D8F", ":"),
    "asari": ("asari", "#E69F00", "-"),
    "masscube": ("MassCube", "#D55E00", "-"),
    "mzmine": ("MZmine", "#CC79A7", "-"),
    "xcms": ("XCMS (centWave)", "#6C757D", "-"),
    "qalgorithms": ("qAlgorithms", "#8C564B", "-"),
}


def _style(tool: str) -> tuple[str, str, str]:
    return TOOL_STYLE.get(tool, (tool, "#333333", "-"))


def _setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def plot_fig1_mtbls733(report: dict[str, Any], out_dir: Path) -> Path | None:
    p1 = report.get("pillar1_mtbls733")
    if not p1 or not p1.get("tools"):
        return None
    tools = {t: m for t, m in p1["tools"].items() if m.get("status") == "ok"}
    if not tools:
        return None

    ref_prefix = "gt" if any(f"gt_recall" in m for m in tools.values()) else "consensus"
    ds_label = str(p1.get("dataset_label") or "MTBLS733")
    short_ds = ds_label.split("__")[0]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6), constrained_layout=True)

    # Panel A: Recall, Diff Marker F1 & Clean Features
    ax = axes[0]
    t_names = list(tools.keys())
    x = np.arange(len(t_names))
    recalls = [float(tools[t].get(f"{ref_prefix}_recall") or 0.0) for t in t_names]
    f1s = [float(tools[t].get(f"{ref_prefix}_diff_f1") or 0.0) for t in t_names]
    w = 0.36
    ax.bar(x - w / 2, recalls, w, label="Reference Recall", color="#0072B2", alpha=0.9)
    if any(v > 0 for v in f1s):
        ax.bar(x + w / 2, f1s, w, label="Diff Marker F1", color="#009E73", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([_style(t)[0] for t in t_names], rotation=32, ha="right", fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title(f"A. {short_ds} Consensus Recovery")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: log2FC Parity Scatter (primary ChromaFM vs top baselines)
    ax = axes[1]
    ax.plot([-6, 6], [-6, 6], "--", color="#999999", lw=1.0, zorder=1)
    for t in t_names:
        sc = tools[t].get(f"{ref_prefix}_fc_scatter")
        if not sc or not sc.get("true"):
            continue
        lbl, col, _ = _style(t)
        r_v = tools[t].get(f"{ref_prefix}_log2fc_r")
        mae_v = tools[t].get(f"{ref_prefix}_log2fc_mae")
        txt = f"{lbl} (r={r_v:.3f}, MAE={mae_v:.2f})" if (r_v is not None and mae_v is not None) else lbl
        ax.scatter(sc["true"], sc["pred"], s=10, alpha=0.45, color=col, label=txt, edgecolors="none")
    ax.set_xlabel("Reference log2(SA / SB)")
    ax.set_ylabel("Measured log2(SA / SB)")
    ax.set_title("B. Fold-Change Quantification Parity")
    ax.legend(fontsize=7.2, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel C: Within-group Replicate CV ECDF
    ax = axes[2]
    ax.axvline(0.20, color="#BB0000", ls="--", lw=1.0, alpha=0.7, label="20% CV guideline")
    for t in t_names:
        ecdf = tools[t].get("replicate_cv_ecdf")
        if not ecdf:
            continue
        lbl, col, ls = _style(t)
        med = tools[t].get("replicate_median_cv")
        ax.plot(ecdf["cv_grid"], ecdf["cdf"], color=col, ls=ls, lw=2.0, label=f"{lbl} (med={med:.2f})" if med else lbl)
    ax.set_xlim(0.0, 0.75)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Within-Group Replicate CV (RSD)")
    ax.set_ylabel("Cumulative Fraction of Features")
    ax.set_title("C. MTBLS733 Replicate Precision ECDF")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(alpha=0.25)

    fig.suptitle(f"Figure 1: 2-Group Differential Quantification Benchmark ({ds_label})", fontweight="bold", y=1.03)
    out_p = out_dir / "fig1_mtbls733_differential.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_fig2_real_qc(report: dict[str, Any], out_dir: Path) -> Path | None:
    p2 = {k: v for k, v in report.get("pillar2_real", {}).items() if isinstance(v, dict) and v.get("tools")}
    if not p2:
        return None

    all_tools: list[str] = []
    for cdata in p2.values():
        for t, m in cdata["tools"].items():
            if m.get("status") == "ok" and t not in all_tools:
                all_tools.append(t)
    if not all_tools:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 4.8), constrained_layout=True)

    # Panel A: Macro-averaged Pooled-QC CV ECDF across all real cohorts
    ax = axes[0]
    ax.axvline(0.15, color="#888888", ls=":", lw=1.0, alpha=0.8)
    ax.axvline(0.20, color="#BB0000", ls="--", lw=1.0, alpha=0.75, label="20% QC CV")
    for t in all_tools:
        cdfs = []
        meds = []
        grid = None
        for cdata in p2.values():
            m = cdata["tools"].get(t)
            if m and m.get("status") == "ok" and m.get("qc_cv_ecdf"):
                grid = m["qc_cv_ecdf"]["cv_grid"]
                cdfs.append(m["qc_cv_ecdf"]["cdf"])
                if m.get("qc_median_cv") is not None:
                    meds.append(float(m["qc_median_cv"]))
        if cdfs and grid is not None:
            mean_cdf = np.mean(np.asarray(cdfs), axis=0)
            lbl, col, ls = _style(t)
            med_s = f" (med={np.median(meds)*100:.1f}%)" if meds else ""
            ax.plot(grid, mean_cdf, color=col, ls=ls, lw=2.0, label=f"{lbl}{med_s}")
    ax.set_xlim(0.0, 0.75)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Pooled-QC Technical CV (No Post-Hoc Correction)")
    ax.set_ylabel("Mean Cumulative Fraction")
    ax.set_title(f"A. Real-Cohort Pooled-QC CV ECDF (n={len(p2)} cohorts)")
    ax.legend(fontsize=7.3, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel B: Pairwise Matched-Peak CV (ChromaFM-Peak+GAT vs each competitor on exact shared peaks)
    ax = axes[1]
    ref_tool = "chromafm_peak_gat" if "chromafm_peak_gat" in all_tools else all_tools[0]
    others = [t for t in all_tools if t not in (ref_tool, "chromafm_peak_gat_cpu", "chromafm_peak")]
    self_cvs: list[float] = []
    other_cvs: list[float] = []
    win_rates: list[float] = []
    valid_others: list[str] = []
    for ob in others:
        s_list, o_list, w_list = [], [], []
        for cdata in p2.values():
            pw = cdata.get("pairwise_matched_qc", {}).get(ref_tool, {}).get(ob)
            if pw and pw.get("median_cv_self") is not None and pw.get("median_cv_other") is not None:
                s_list.append(float(pw["median_cv_self"]) * 100.0)
                o_list.append(float(pw["median_cv_other"]) * 100.0)
                if pw.get("win_rate_self") is not None:
                    w_list.append(float(pw["win_rate_self"]) * 100.0)
        if s_list:
            valid_others.append(ob)
            self_cvs.append(float(np.mean(s_list)))
            other_cvs.append(float(np.mean(o_list)))
            win_rates.append(float(np.mean(w_list)) if w_list else 50.0)
    if valid_others:
        y = np.arange(len(valid_others))
        h = 0.35
        ax.barh(y - h / 2, self_cvs, h, color="#0072B2", label=_style(ref_tool)[0])
        ax.barh(y + h / 2, other_cvs, h, color="#E69F00", label="Competitor (exact same peaks)")
        for idx, wr in enumerate(win_rates):
            ax.text(max(self_cvs[idx], other_cvs[idx]) + 0.5, idx, f"win {wr:.0f}%", va="center", fontsize=8)
        ax.set_yticks(y)
        ax.set_yticklabels([f"vs {_style(t)[0]}" for t in valid_others], fontsize=8)
        ax.set_xlabel("Matched-Peak Median QC CV (%)  [Lower = Better]")
        ax.set_title("B. Apples-to-Apples Matched-Peak CV")
        ax.legend(fontsize=7.5)
        ax.grid(axis="x", alpha=0.25)
    else:
        ax.text(0.5, 0.5, "Insufficient pairwise matches", ha="center", va="center")
        ax.set_axis_off()

    # Panel C: Mean QC Completeness (%) vs Mean Clean Feature Yield (CV<=20%)
    ax = axes[2]
    for t in all_tools:
        comps = [float(c["tools"][t]["qc_completeness"]) * 100.0 for c in p2.values() if t in c["tools"] and c["tools"][t].get("qc_completeness") is not None]
        cleans = [float(c["tools"][t]["qc_n_under_20"]) for c in p2.values() if t in c["tools"] and c["tools"][t].get("qc_n_under_20") is not None]
        if comps and cleans:
            lbl, col, _ = _style(t)
            ax.scatter(np.mean(comps), np.mean(cleans), s=95, color=col, edgecolors="black", lw=0.6, label=lbl, zorder=3)
    ax.set_xlabel("Mean Pooled-QC Replicate Completeness (%)")
    ax.set_ylabel("Mean Clean Features (QC CV ≤ 20%)")
    ax.set_title("C. Completeness vs Clean Feature Yield")
    ax.legend(fontsize=7.5, loc="best")
    ax.grid(alpha=0.25)

    fig.suptitle("Figure 2: Real-Cohort Technical Reproducibility & Matched-Peak Precision", fontweight="bold", y=1.03)
    out_p = out_dir / "fig2_real_qc_reproducibility.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_fig3_pareto_ms2_c13(report: dict[str, Any], out_dir: Path) -> Path | None:
    p2 = {k: v for k, v in report.get("pillar2_real", {}).items() if isinstance(v, dict) and v.get("tools")}
    if not p2:
        return None
    all_tools: list[str] = []
    for cdata in p2.values():
        for t, m in cdata["tools"].items():
            if m.get("status") == "ok" and t not in all_tools:
                all_tools.append(t)
    if not all_tools:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Panel A: Clean Features vs Real DDA-MS2 Precursor Recall Pareto
    ax = axes[0]
    plotted = False
    for t in all_tools:
        ms2_vals, clean_vals = [], []
        for cdata in p2.values():
            m = cdata["tools"].get(t)
            if m and m.get("status") == "ok" and m.get("ms2_precursor_recall") is not None:
                ms2_vals.append(float(m["ms2_precursor_recall"]) * 100.0)
                clean_vals.append(float(m.get("qc_n_under_20") or 0.0))
        if ms2_vals:
            plotted = True
            lbl, col, _ = _style(t)
            ax.scatter(np.mean(ms2_vals), np.mean(clean_vals), s=110, color=col, edgecolors="black", lw=0.7, label=lbl, zorder=3)
    if plotted:
        ax.set_xlabel("Real DDA-MS2 Precursor Recall (%)  [Higher = Better]")
        ax.set_ylabel("Mean Clean Features (QC CV ≤ 20%)  [Higher = Better]")
        ax.set_title("A. Sensitivity-Precision Pareto Frontier (Unseen DDA Cohorts)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    else:
        ax.text(0.5, 0.5, "No DDA-MS2 cohorts in report", ha="center", va="center")
        ax.set_axis_off()

    # Panel B: 13C Isotopologue Pair Recovery
    ax = axes[1]
    t_ok, c13_means = [], []
    for t in all_tools:
        vals = [float(c["tools"][t].get("n_c13_pairs") or 0.0) for c in p2.values() if t in c["tools"] and c["tools"][t].get("status") == "ok"]
        if vals:
            t_ok.append(t)
            c13_means.append(float(np.mean(vals)))
    x = np.arange(len(t_ok))
    colors = [_style(t)[1] for t in t_ok]
    ax.bar(x, c13_means, color=colors, edgecolor="black", linewidth=0.5, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([_style(t)[0] for t in t_ok], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Mean Valid 13C Isotopologue Pairs / Cohort")
    ax.set_title("B. Chemical Structure Fidelity (13C Pair Recovery)")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 3: Chemical Sensitivity (DDA-MS2 Recall & 13C Isotopologues)", fontweight="bold", y=1.03)
    out_p = out_dir / "fig3_pareto_ms2_and_c13.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_fig4_dilution_and_nongaussian(report: dict[str, Any], out_dir: Path) -> Path | None:
    p3 = {k: v for k, v in report.get("pillar3_synthetic", {}).items() if isinstance(v, dict) and v.get("tools")}
    p2 = {k: v for k, v in report.get("pillar2_real", {}).items() if isinstance(v, dict) and v.get("tools")}
    if not p3 and not p2:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))

    # Panel A: Non-Gaussian & Co-eluting Isomer Recovery + Overall F1 (Synthetic Orbitrap + Q-TOF)
    ax = axes[0]
    if p3:
        t_list = []
        for sdata in p3.values():
            for t, m in sdata["tools"].items():
                if m.get("status") == "ok" and t not in t_list:
                    t_list.append(t)
        f1_m, asym_m, coel_m = [], [], []
        for t in t_list:
            f1_m.append(float(np.mean([s["tools"][t].get("f1") or 0.0 for s in p3.values() if t in s["tools"] and s["tools"][t].get("status") == "ok"])))
            asym_m.append(float(np.mean([s["tools"][t].get("asymmetric_recall") or 0.0 for s in p3.values() if t in s["tools"] and s["tools"][t].get("status") == "ok"])))
            coel_m.append(float(np.mean([s["tools"][t].get("coeluting_recall") or 0.0 for s in p3.values() if t in s["tools"] and s["tools"][t].get("status") == "ok"])))
        x = np.arange(len(t_list))
        w = 0.26
        ax.bar(x - w, f1_m, w, label="Overall F1", color="#0072B2")
        ax.bar(x, asym_m, w, label="Asymmetric (HILIC/Fronting) Recall", color="#E69F00")
        ax.bar(x + w, coel_m, w, label="Co-Eluting Isomer Recall", color="#009E73")
        ax.set_xticks(x)
        ax.set_xticklabels([_style(t)[0] for t in t_list], rotation=30, ha="right", fontsize=8)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Score")
        ax.set_title("A. Non-Gaussian & Co-Eluting Isomer Recovery")
        ax.legend(fontsize=7.5)
        ax.grid(axis="y", alpha=0.25)
    else:
        ax.text(0.5, 0.5, "No synthetic stress test in report", ha="center", va="center")
        ax.set_axis_off()

    # Panel B: Serial Dilution Linearity (R^2 vs Slope Accuracy)
    ax = axes[1]
    dil_sources = {**p2, **p3}
    t_dil: dict[str, tuple[list[float], list[float]]] = {}
    for cdata in dil_sources.values():
        for t, m in cdata.get("tools", {}).items():
            if m.get("status") == "ok" and m.get("dil_median_r2") is not None and m.get("dil_median_slope") is not None:
                t_dil.setdefault(t, ([], []))
                t_dil[t][0].append(float(m["dil_median_r2"]))
                t_dil[t][1].append(float(m["dil_median_slope"]))
    if t_dil:
        ax.axvline(1.0, color="#BB0000", ls="--", lw=1.0, alpha=0.75, label="Ideal slope = 1.00")
        for t, (r2s, sls) in t_dil.items():
            lbl, col, _ = _style(t)
            ax.scatter(np.mean(sls), np.mean(r2s), s=110, color=col, edgecolors="black", lw=0.7, label=lbl, zorder=3)
        ax.set_xlabel("Median Dilution Slope  [Ideal = 1.00]")
        ax.set_ylabel("Median Serial Dilution $R^2$  [Ideal = 1.00]")
        ax.set_title("B. Quantitative Serial Dilution Linearity")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    else:
        ax.text(0.5, 0.5, "No serial dilution data in report", ha="center", va="center")
        ax.set_axis_off()

    fig.suptitle("Figure 4: Non-Gaussian Peak Physics & Serial Dilution Linearity", fontweight="bold", y=1.03)
    out_p = out_dir / "fig4_dilution_and_nongaussian.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_fig5_compute(report: dict[str, Any], out_dir: Path) -> Path | None:
    # Aggregate wall-clock throughput (runs/min) & Peak RSS RAM (GB) across all cohorts
    speed_by_tool: dict[str, list[float]] = {}
    ram_by_tool: dict[str, list[float]] = {}
    params_by_tool: dict[str, int] = {}

    sources: list[dict[str, Any]] = []
    if isinstance(report.get("pillar1_mtbls733"), dict) and report["pillar1_mtbls733"].get("tools"):
        sources.append(report["pillar1_mtbls733"]["tools"])
    for sec in ("pillar2_real", "pillar3_synthetic"):
        for v in report.get(sec, {}).values():
            if isinstance(v, dict) and v.get("tools"):
                sources.append(v["tools"])

    for tmap in sources:
        for t, m in tmap.items():
            if m.get("status") != "ok":
                continue
            if m.get("runs_per_min"):
                speed_by_tool.setdefault(t, []).append(float(m["runs_per_min"]))
            if m.get("peak_rss_mb"):
                ram_by_tool.setdefault(t, []).append(float(m["peak_rss_mb"]) / 1024.0)
            params_by_tool[t] = int(m.get("n_manual_params", 0))

    tools = list(speed_by_tool.keys())
    if not tools:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.5))
    x = np.arange(len(tools))
    colors = [_style(t)[1] for t in tools]
    labels = [_style(t)[0] for t in tools]

    # Panel A: Throughput (runs/min, log scale)
    ax = axes[0]
    med_spd = [float(np.median(speed_by_tool[t])) for t in tools]
    bars = ax.bar(x, med_spd, color=colors, edgecolor="black", lw=0.5, alpha=0.9)
    ax.set_yscale("log")
    for b, val in zip(bars, med_spd, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, val * 1.12, f"{val:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Median Throughput (runs / min, log scale)")
    ax.set_title("A. Wall-Clock Processing Throughput")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Peak RSS Memory (GB) annotated with # manual parameters
    ax = axes[1]
    med_ram = [float(np.median(ram_by_tool.get(t, [0.0]))) for t in tools]
    bars = ax.bar(x, med_ram, color=colors, edgecolor="black", lw=0.5, alpha=0.9)
    for b, t, val in zip(bars, tools, med_ram, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.05, f"{val:.2f} GB\n({params_by_tool.get(t, 0)} params)", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Median Peak RSS Memory (GB)")
    ax.set_title("B. Peak Memory Footprint & Manual Tuning Burden")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 5: Computational Efficiency & Zero-Tuning Comparison", fontweight="bold", y=1.03)
    out_p = out_dir / "fig5_compute_efficiency.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def generate_all_figures(report: dict[str, Any], out_dir: Path) -> list[Path]:
    _setup_rc()
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for fn in (
        plot_fig1_mtbls733,
        plot_fig2_real_qc,
        plot_fig3_pareto_ms2_c13,
        plot_fig4_dilution_and_nongaussian,
        plot_fig5_compute,
    ):
        p = fn(report, out_dir)
        if p is not None:
            saved.append(p)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication figures from Phase 1 paper benchmark JSON.")
    parser.add_argument("--report-json", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    report = json.loads(Path(args.report_json).read_text(encoding="utf-8"))
    saved = generate_all_figures(report, Path(args.output_dir))
    print(f"[plot] Saved {len(saved)} figures -> {[str(p) for p in saved]}", flush=True)


if __name__ == "__main__":
    main()
