#!/usr/bin/env python3
"""Generate 3 publication-grade figures for Challenge 3.14 (mexpsimu Novelty vs. QC)."""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results" / "challenge_314"
FIG_DIR = RES_DIR / "figures"
DOCS_FIG_DIR = ROOT / "docs" / "figures"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def plot_fig1_spatial_showcase() -> Path:
    z = np.load(RES_DIR / "challenge_314_spatial_showcase.npz")
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.6))

    pred_cmap = ListedColormap(["#f1f5f9", "#64748b", "#ef4444", "#10b981"])
    gt_cmap = ListedColormap(["#f8fafc", "#0f766e", "#f97316"])

    rows_meta = [
        ("artificial_defect_cAFM", "SPM: artificial_defect_cAFM (50×50, 10% budget)"),
        ("cryo_sei_id1385", "Cryo-STEM EELS: cryo_sei_id1385 via mexpsimu (40×40, 10% budget)"),
    ]

    for row_idx, (ds, label) in enumerate(rows_meta):
        survey = z[f"{ds}_survey"]
        gt_nov = z[f"{ds}_gt_nov"]
        art_map = z[f"{ds}_art_map"]
        naive = z[f"{ds}_naive_chaser_pred"]
        pace = z[f"{ds}_pace_sei_3gate_pred"]

        gt_vis = np.zeros_like(gt_nov, dtype=int)
        gt_vis[gt_nov == 1] = 1
        gt_vis[art_map == 1] = 2

        ax0, ax1, ax2, ax3 = axes[row_idx]
        ax0.imshow(survey, cmap="viridis")
        ax0.set_title(f"{label.split(':')[0]} Survey Scan\n({ds})", fontsize=10)
        ax0.set_xticks([]); ax0.set_yticks([])

        ax1.imshow(gt_vis, cmap=gt_cmap, vmin=0, vmax=2, interpolation="nearest")
        ax1.set_title("Ground Truth\n(Teal=Novelty, Orange=Artifacts)", fontsize=10)
        ax1.set_xticks([]); ax1.set_yticks([])

        ax2.imshow(naive, cmap=pred_cmap, vmin=0, vmax=3, interpolation="nearest")
        ax2.set_title("Naive Outlier Chaser\n(Chases Spikes & Transients)", fontsize=10)
        ax2.set_xticks([]); ax2.set_yticks([])

        ax3.imshow(pace, cmap=pred_cmap, vmin=0, vmax=3, interpolation="nearest")
        ax3.set_title("PACE-SEI 3-Gate (Ours)\n(Rejects Artifacts, Maps Novelty)", fontsize=10)
        ax3.set_xticks([]); ax3.set_yticks([])

    legend_handles = [
        mpatches.Patch(color="#f1f5f9", label="Unvisited"),
        mpatches.Patch(color="#64748b", label="Visited Normal"),
        mpatches.Patch(color="#ef4444", label="Rejected QC Artifact (Gate 1/3)"),
        mpatches.Patch(color="#10b981", label="Confirmed Physical Novelty"),
        mpatches.Patch(color="#0f766e", label="GT Physical Novelty"),
        mpatches.Patch(color="#f97316", label="GT Injected QC Artifacts"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=6,
        frameon=True,
        fontsize=8.6,
    )
    fig.suptitle(
        "Challenge 3.14 Spatial Behavior Across SPM & Cryo-STEM EELS via mexpsimu (Seed 0, 10% Probe Budget)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out = FIG_DIR / "fig1_314_novelty_vs_qc_spatial_maps.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_fig2_quantitative(summary_rows: list[dict], summary_json: dict) -> Path:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(15.4, 6.4))

    datasets = [
        "PTO_BEPS_1d3um",
        "PTO_BEPS_1d7um",
        "PTO_BEPS_3um",
        "artificial_defect_cAFM",
        "cryo_sei_id964",
        "cryo_sei_id1385",
    ]
    short_labels = ["PTO BEPS\n1.3 μm", "PTO BEPS\n1.7 μm", "PTO BEPS\n3.0 μm", "Defect\ncAFM", "Cryo-SEI\nid964", "Cryo-SEI\nid1385"]
    policies = [
        ("uniform_random", "Uniform Random", "#94a3b8"),
        ("naive_chaser", "Naive Outlier Chaser", "#f59e0b"),
        ("single_spectrum_qc", "Single-Spectrum QC", "#3b82f6"),
        ("pace_sei_3gate", "PACE-SEI 3-Gate (Ours)", "#0f766e"),
    ]

    x = np.arange(len(datasets), dtype=float)
    w = 0.20

    by_key = {(r["dataset"], r["policy"]): r for r in summary_rows}

    for i, (pol, lbl, col) in enumerate(policies):
        vals = [float(by_key[(d, pol)]["novelty_f1_mean"]) for d in datasets]
        bars = ax_a.bar(x + (i - 1.5) * w, vals, w, label=lbl, color=col, edgecolor="#1e293b", linewidth=0.5)
        if pol == "pace_sei_3gate":
            for b, v in zip(bars, vals):
                ax_a.text(b.get_x() + b.get_width() / 2.0, v + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#134e4a")

    ax_a.axvline(3.5, color="#cbd5e1", linestyle="--", lw=1.2)
    ax_a.text(1.5, 0.90, "Official 3.14 SPM Presets (BEPS / cAFM)", ha="center", fontsize=9.2, fontweight="bold", color="#334155")
    ax_a.text(4.5, 0.90, "Cryo-STEM EELS\n(mexpsimu .npz)", ha="center", fontsize=9.2, fontweight="bold", color="#334155")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(short_labels, fontsize=9)
    ax_a.set_ylabel("Novelty vs. Artifact F1 Score  [higher is better]")
    ax_a.set_ylim(0, 0.98)
    ax_a.set_title("A. Physical Novelty Classification F1 (Seeds 0–2, 10% Budget)")
    ax_a.grid(axis="y", linestyle=":", alpha=0.5)
    ax_a.legend(loc="upper left", bbox_to_anchor=(0.0, 0.86), fontsize=8.2, frameon=True, framealpha=0.95)

    # Panel B: Wasted refinement probes (%) on artifact-chasing baselines vs 3-Gate
    policies_b = policies[1:]
    wb = 0.25
    for i, (pol, lbl, col) in enumerate(policies_b):
        vals = [float(by_key[(d, pol)]["wasted_probe_pct"]) for d in datasets]
        bars = ax_b.bar(x + (i - 1.0) * wb, vals, wb, label=lbl, color=col, edgecolor="#1e293b", linewidth=0.5)
        if pol == "pace_sei_3gate":
            for b, v in zip(bars, vals):
                ax_b.text(b.get_x() + b.get_width() / 2.0 + 0.03, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#134e4a")

    agg = summary_json["aggregate_by_policy"]
    ax_b.text(
        0.5,
        0.91,
        f"Mean Wasted Probes: Naive {agg['naive_chaser']['all_6_wasted_probe_pct']:.1f}% → "
        f"Single-QC {agg['single_spectrum_qc']['all_6_wasted_probe_pct']:.1f}% → "
        f"PACE-SEI 3-Gate {agg['pace_sei_3gate']['all_6_wasted_probe_pct']:.1f}%\n"
        f"Flagged Artifact Rejection: PACE-SEI 3-Gate {agg['pace_sei_3gate']['all_6_outlier_art_rej_pct']:.1f}%",
        transform=ax_b.transAxes,
        ha="center",
        va="top",
        fontsize=8.5,
        fontweight="bold",
        color="#0f766e",
        bbox=dict(boxstyle="round,pad=0.28", fc="#f0fdfa", ec="#0f766e", lw=0.8),
    )

    ax_b.axvline(3.5, color="#cbd5e1", linestyle="--", lw=1.2)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(short_labels, fontsize=9)
    ax_b.set_ylabel("Wasted Refinement Probes on Artifacts (%)  [lower is better]")
    ax_b.set_ylim(0, 40)
    ax_b.set_title("B. Experimental Budget Wasted Chasing Artifacts (10% Budget)")
    ax_b.grid(axis="y", linestyle=":", alpha=0.5)
    ax_b.legend(loc="upper right", bbox_to_anchor=(0.99, 0.77), fontsize=8.2, frameon=True, framealpha=0.95)

    fig.suptitle(
        "Challenge 3.14 Quantitative Benchmark Across All 6 Datasets (mexpsimu + Cryo-STEM EELS, Seeds 0–2)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "fig2_314_classification_and_efficiency.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_fig3_physics_diagnostic(qc_rows: list[dict], summary_rows: list[dict]) -> Path:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(15.0, 6.2))

    # Panel A: Gate 1 f_hf vs spike_score cleanly separates broadband read-noise vs spikes vs smooth curves
    groups = [
        ("novelty", "True Physical Novelty", "#0f766e", "o", 46, 0.78),
        ("artifact_transient", "Transient Drift Artifact (Smooth)", "#f59e0b", "s", 46, 0.80),
        ("artifact_read_noise", "Read-Noise Burst Artifact", "#dc2626", "^", 55, 0.82),
        ("artifact_spike", "Impulse Spike / Cosmic-Ray Artifact", "#7c3aed", "D", 55, 0.85),
    ]
    for lbl, name, col, mk, sz, alp in groups:
        sub = [r for r in qc_rows if r["true_label"] == lbl]
        if not sub:
            continue
        xs = [float(r["f_hf"]) for r in sub]
        ys = [float(r["spike_score"]) for r in sub]
        ax_a.scatter(xs, ys, s=sz, c=col, marker=mk, alpha=alp, edgecolors="#0f172a", linewidth=0.5, label=f"{name} (n={len(sub)})")

    ax_a.axvline(0.85, color="#dc2626", linestyle="--", lw=1.6, label=r"Gate 1 Noise Cap ($f_{\mathrm{hf}} = 0.85$)")
    ax_a.axhline(0.45, color="#7c3aed", linestyle="--", lw=1.6, label="Gate 1 Spike Cap (top-6 energy = 0.45)")
    ax_a.set_xlim(-0.02, 1.32)
    ax_a.set_ylim(-0.03, 1.08)
    ax_a.set_xlabel(r"High-Frequency Residual Variance Fraction $f_{\mathrm{hf}}$")
    ax_a.set_ylabel("Top-6 High-Pass Channel Energy Concentration (Spike Score)")
    ax_a.set_title("A. Gate 1 Physics Space Across All Flagged Outliers (SPM + EELS)")
    ax_a.grid(True, linestyle=":", alpha=0.5)
    ax_a.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.95)

    # Panel B: Gate 3 necessity — Rejection rate by artifact class (Gate 1 vs 3-Gate) + Cross-Modality Precision
    classes = ["artifact_read_noise", "artifact_spike", "artifact_transient"]
    cls_labels = ["Read-Noise\nBursts", "Impulse\nSpikes", "Smooth Single-Pixel\nTransients (Hard)"]
    g1_rates = []
    g3_rates = []
    for cl in classes:
        sub = [r for r in qc_rows if r["true_label"] == cl]
        n = max(len(sub), 1)
        g1_rej = sum(1 for r in sub if (float(r["f_hf"]) >= 0.85 or float(r["spike_score"]) >= 0.45))
        g3_rej = sum(1 for r in sub if r["pred_label"] == "artifact")
        g1_rates.append(100.0 * g1_rej / n)
        g3_rates.append(100.0 * g3_rej / n)

    xc = np.arange(len(classes), dtype=float)
    wc = 0.30
    b1 = ax_b.bar(xc - 0.52 * wc, g1_rates, wc, label="Single-Spectrum QC (Gate 1 Only)", color="#3b82f6", edgecolor="#1e3a8a", linewidth=0.6)
    b2 = ax_b.bar(xc + 0.52 * wc, g3_rates, wc, label="PACE-SEI 3-Gate (Gates 1 + 2 + 3)", color="#0f766e", edgecolor="#134e4a", linewidth=0.7)

    for rect, v in zip(b1, g1_rates):
        ax_b.text(rect.get_x() + rect.get_width() / 2.0, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1e3a8a")
    for rect, v in zip(b2, g3_rates):
        ax_b.text(rect.get_x() + rect.get_width() / 2.0, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#134e4a")

    ax_b.annotate(
        "Gate 3 catches smooth\nsingle-pixel transients that\nfool single-spectrum filters!",
        xy=(2 + 0.52 * wc, g3_rates[2]),
        xytext=(1.15, 76.0),
        ha="center",
        fontsize=8.6,
        fontweight="bold",
        color="#0f766e",
        bbox=dict(boxstyle="round,pad=0.28", fc="#f0fdfa", ec="#0f766e", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.1),
    )

    ax_b.set_xticks(xc)
    ax_b.set_xticklabels(cls_labels, fontsize=9.3)
    ax_b.set_ylabel("Outlier Artifact Rejection Rate (%)  [higher is better]")
    ax_b.set_ylim(0, 114)
    ax_b.set_title("B. Artifact Rejection Breakdown: Why Gate 3 Spatial Coherence Matters")
    ax_b.grid(axis="y", linestyle=":", alpha=0.5)
    ax_b.legend(loc="upper right", fontsize=8.4, frameon=True, framealpha=0.95)

    fig.suptitle(
        "Scale-Invariant Physics Diagnostics Across BEPS, cAFM, and Cryo-STEM EELS Outliers",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "fig3_314_cross_modality_generalization.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_fig4_real_spectra() -> Path:
    z = np.load(RES_DIR / "challenge_314_spectral_traces.npz")
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.4))

    panels = [
        (
            "PTO_BEPS_1d3um",
            "A. Official 3.14 SPM: Ferroelectric BEPS\n(PTO_BEPS_1d3um, Piezoresponse)",
            "Excitation Sweep Step (±12 V Bipolar Cycles)",
            "Piezoresponse (mV)",
            1e3,
            False,
        ),
        (
            "artificial_defect_cAFM",
            "B. Official 3.14 SPM: Conductive AFM\n(artificial_defect_cAFM, Defect I–V)",
            "Voltage Sweep Step (Bias Waveform)",
            "Tunneling Current (nA)",
            1e9,
            False,
        ),
        (
            "cryo_sei_id1385",
            "C. Cryo-STEM EELS via mexpsimu .npz\n(cryo_sei_id1385, JEOL NEOARM 100 K)",
            "Energy Loss (eV)",
            "Intensity (e⁻ / bin)",
            1.0,
            True,
        ),
    ]

    styles = [
        ("normal", "Normal Background", "#475569", "-", 1.4, 0.85, 3),
        ("novelty", "True Physical Novelty", "#0f766e", "-", 2.1, 0.98, 5),
        ("artifact_transient", "Smooth Transient (Gate 3 Catch)", "#f59e0b", "--", 1.7, 0.92, 4),
        ("artifact_read_noise", "Read-Noise Burst (Gate 1 Catch)", "#dc2626", "-", 0.85, 0.65, 2),
        ("artifact_spike", "Impulse Spike (Gate 1 Catch)", "#7c3aed", "-", 1.3, 0.85, 4),
    ]

    for ax, (ds, title, xlabel, ylabel, scale, is_eels) in zip(axes, panels):
        v = z[f"{ds}_vstep"]
        x = v if is_eels else np.arange(len(v), dtype=float)
        ymax_list = []
        ymin_list = []
        for tag, lbl, col, ls, lw, alp, zord in styles:
            y = np.asarray(z[f"{ds}_{tag}"], dtype=np.float64) * scale
            ax.plot(x, y, linestyle=ls, color=col, linewidth=lw, alpha=alp, zorder=zord, label=lbl)
            ymax_list.append(float(np.max(y)))
            ymin_list.append(float(np.min(y)))

        if is_eels:
            for e_ev, edge_lbl in [(284.0, "C K"), (401.0, "N K"), (532.0, "O K"), (685.0, "F K")]:
                ax.axvline(e_ev, color="#94a3b8", linestyle=":", lw=1.1, zorder=1)
                ax.text(
                    e_ev + 6.0,
                    max(ymax_list) * 0.93,
                    edge_lbl,
                    fontsize=8.2,
                    fontweight="bold",
                    color="#334155",
                    va="top",
                )

        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle=":", alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=5,
        frameon=True,
        fontsize=8.8,
    )
    fig.suptitle(
        "Real Recorded Spectra & Quality-Control Artifact Signatures Across SPM and Cryo-STEM EELS (13 Orders of Magnitude Scale Range)",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.875])
    out = FIG_DIR / "fig4_314_real_spectra_and_artifacts.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_FIG_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows = _read_csv(RES_DIR / "challenge_314_summary.csv")
    qc_rows = _read_csv(RES_DIR / "challenge_314_qc_features.csv")
    summary_json = json.loads((RES_DIR / "challenge_314_summary.json").read_text(encoding="utf-8"))

    outs = [
        plot_fig1_spatial_showcase(),
        plot_fig2_quantitative(summary_rows, summary_json),
        plot_fig3_physics_diagnostic(qc_rows, summary_rows),
        plot_fig4_real_spectra(),
    ]
    for p in outs:
        shutil.copy2(p, DOCS_FIG_DIR / p.name)
        print(f"Generated {p} & docs copy ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
