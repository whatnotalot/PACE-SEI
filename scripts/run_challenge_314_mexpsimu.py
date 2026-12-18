#!/usr/bin/env python3
"""Run Challenge 3.14 (mexpsimu Active Novelty Discovery vs. Quality Control) benchmark suite.

Evaluates 4 active policies across all 4 official mexpsimu SPM presets
(PTO_BEPS_1d3um, PTO_BEPS_1d7um, PTO_BEPS_3um, artificial_defect_cAFM) and
2 real JEOL NEOARM STEM-Bank-26 cryo-SEI EELS cubes (cryo_sei_id964, cryo_sei_id1385)
wrapped via mexpsimu custom .npz presets.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "plugins" / "edmore"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mexpsimu_adapter as ma  # noqa: E402
import novelty_qc_engine as nqc  # noqa: E402

OUT_DIR = ROOT / "results" / "challenge_314"
DOCS_OUT = ROOT / "docs" / "challenge_314"
PRESET_DIR = ROOT / "data" / "mexpsimu_presets"

DATASETS = (
    "PTO_BEPS_1d3um",
    "PTO_BEPS_1d7um",
    "PTO_BEPS_3um",
    "artificial_defect_cAFM",
    "cryo_sei_id964",
    "cryo_sei_id1385",
)
POLICIES = ("uniform_random", "naive_chaser", "single_spectrum_qc", "pace_sei_3gate")
SEEDS = (0, 1, 2)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Empty rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_OUT.mkdir(parents=True, exist_ok=True)

    # Export STEM-Bank-26 .dm4 cubes as mexpsimu-compatible .npz presets
    ma.export_dm4_as_mexpsimu_preset("964", PRESET_DIR)
    ma.export_dm4_as_mexpsimu_preset("1385", PRESET_DIR)

    trial_rows: list[dict] = []
    qc_features: list[dict] = []
    showcase: dict[str, np.ndarray] = {}

    for ds in DATASETS:
        is_stem = ds.startswith("cryo_sei")
        modality = "Cryo-STEM EELS" if is_stem else "SPM (BEPS / cAFM)"
        for pol in POLICIES:
            for seed in SEEDS:
                env = ma.CorruptedMicroscope(
                    ds,
                    data_dir=PRESET_DIR,
                    seed=seed,
                    enforce_dose_guard=is_stem,
                )
                out = nqc.run_active_policy(env, pol, budget_frac=0.10, seed=seed)
                m = out["metrics"]
                m["modality"] = modality
                trial_rows.append(m)

                if pol == "pace_sei_3gate":
                    for rec in out["outlier_records"]:
                        qc_features.append({"dataset": ds, "modality": modality, "seed": seed, **rec})

                # Store clean spatial showcase maps (seed 0) for cAFM and dim cryo-SEI id1385
                if seed == 0 and ds in ("artificial_defect_cAFM", "cryo_sei_id1385"):
                    if f"{ds}_survey" not in showcase:
                        showcase[f"{ds}_survey"] = env.survey_image.astype(np.float32)
                        showcase[f"{ds}_gt_nov"] = env.novelty_mask.astype(np.uint8)
                        showcase[f"{ds}_art_map"] = np.vectorize(
                            lambda s: 1 if s.startswith("artifact_") else 0
                        )(env.artifact_map).astype(np.uint8)
                    if pol in ("naive_chaser", "pace_sei_3gate"):
                        pmap = np.zeros_like(env.novelty_mask, dtype=np.int8)
                        pmap[out["visited"]] = 1
                        pmap[out["pred_map"] == "artifact"] = 2
                        pmap[out["pred_map"] == "novelty"] = 3
                        showcase[f"{ds}_{pol}_pred"] = pmap

        # Log progress per dataset
        sub_pace = [r for r in trial_rows if r["dataset"] == ds and r["policy"] == "pace_sei_3gate"]
        sub_naive = [r for r in trial_rows if r["dataset"] == ds and r["policy"] == "naive_chaser"]
        print(
            f"[3.14] {ds:24s} | "
            f"pace_sei_3gate F1={np.mean([r['novelty_f1'] for r in sub_pace]):.3f} "
            f"P={np.mean([r['novelty_precision_pct'] for r in sub_pace]):.1f}% "
            f"OutArtRej={np.mean([r['outlier_artifact_rejection_pct'] for r in sub_pace]):.1f}% "
            f"Waste={np.mean([r['wasted_probe_pct'] for r in sub_pace]):.2f}% "
            f"(vs naive Waste={np.mean([r['wasted_probe_pct'] for r in sub_naive]):.2f}%)",
            flush=True,
        )

    # Aggregate summary across seeds per (dataset, policy)
    summary_rows: list[dict] = []
    for ds in DATASETS:
        for pol in POLICIES:
            sub = [r for r in trial_rows if r["dataset"] == ds and r["policy"] == pol]
            guard_vals = [float(r["max_guard_upper_e_a2"]) for r in sub if r["max_guard_upper_e_a2"] is not None]
            summary_rows.append(
                {
                    "dataset": ds,
                    "modality": sub[0]["modality"],
                    "policy": pol,
                    "n_seeds": len(sub),
                    "novelty_f1_mean": round(float(np.mean([r["novelty_f1"] for r in sub])), 4),
                    "novelty_precision_pct": round(float(np.mean([r["novelty_precision_pct"] for r in sub])), 2),
                    "novelty_encounter_recall_pct": round(float(np.mean([r["novelty_encounter_recall_pct"] for r in sub])), 2),
                    "discovery_recall_pct": round(float(np.mean([r["discovery_recall_pct"] for r in sub])), 2),
                    "outlier_artifact_rejection_pct": round(float(np.mean([r["outlier_artifact_rejection_pct"] for r in sub])), 2),
                    "wasted_probe_pct": round(float(np.mean([r["wasted_probe_pct"] for r in sub])), 2),
                    "safety_cap_type": sub[0]["safety_cap_type"],
                    "max_visits_per_pixel": max(int(r["max_visits_per_pixel"]) for r in sub),
                    "max_guard_upper_e_a2": round(max(guard_vals), 4) if guard_vals else None,
                    "guard_compliant_all": all(bool(r["guard_compliant"]) for r in sub),
                }
            )

    # Overall & per-modality aggregate
    agg: dict[str, dict] = {}
    for pol in POLICIES:
        all_p = [r for r in summary_rows if r["policy"] == pol]
        spm_p = [r for r in all_p if r["modality"] == "SPM (BEPS / cAFM)"]
        stem_p = [r for r in all_p if r["modality"] == "Cryo-STEM EELS"]
        agg[pol] = {
            "all_6_f1": round(float(np.mean([r["novelty_f1_mean"] for r in all_p])), 4),
            "all_6_precision_pct": round(float(np.mean([r["novelty_precision_pct"] for r in all_p])), 2),
            "all_6_outlier_art_rej_pct": round(float(np.mean([r["outlier_artifact_rejection_pct"] for r in all_p])), 2),
            "all_6_wasted_probe_pct": round(float(np.mean([r["wasted_probe_pct"] for r in all_p])), 2),
            "all_6_discovery_recall_pct": round(float(np.mean([r["discovery_recall_pct"] for r in all_p])), 2),
            "spm_f1": round(float(np.mean([r["novelty_f1_mean"] for r in spm_p])), 4),
            "spm_wasted_pct": round(float(np.mean([r["wasted_probe_pct"] for r in spm_p])), 2),
            "stem_f1": round(float(np.mean([r["novelty_f1_mean"] for r in stem_p])), 4),
            "stem_wasted_pct": round(float(np.mean([r["wasted_probe_pct"] for r in stem_p])), 2),
        }

    # Verify CumulativeDoseGuard compliance on all cryo_sei runs
    all_guard_ok = all(bool(r["guard_compliant"]) for r in trial_rows)
    if not all_guard_ok:
        raise RuntimeError("CumulativeDoseGuard compliance check failed on Challenge 3.14 benchmark")

    _write_csv(OUT_DIR / "challenge_314_trials.csv", trial_rows)
    _write_csv(OUT_DIR / "challenge_314_summary.csv", summary_rows)
    _write_csv(OUT_DIR / "challenge_314_qc_features.csv", qc_features)
    np.savez_compressed(OUT_DIR / "challenge_314_spatial_showcase.npz", **showcase)

    # Extract real representative raw spectra & injected artifacts across all 3 modalities for Fig 4
    traces: dict[str, np.ndarray] = {}
    for ds in ("PTO_BEPS_1d3um", "artificial_defect_cAFM", "cryo_sei_id1385"):
        env = ma.CorruptedMicroscope(ds, data_dir=PRESET_DIR, seed=0, enforce_dose_guard=ds.startswith("cryo_sei"))
        traces[f"{ds}_vstep"] = np.asarray(env.vstep, dtype=np.float64)
        flat = env.raw_spectra.reshape(env.npix, env.nch)
        med_spec = np.median(flat, axis=0)
        # Normal pixel closest to dataset median; novelty pixel maximally deviating from median inside GT novelty
        dists = np.linalg.norm(flat - med_spec, axis=1)
        norm_mask = (env.artifact_map == "normal").ravel()
        nov_mask = (env.artifact_map == "novelty").ravel()
        r_norm, c_norm = divmod(int(np.where(norm_mask)[0][np.argmin(dists[norm_mask])]), env.nx)
        r_nov, c_nov = divmod(int(np.where(nov_mask)[0][np.argmax(dists[nov_mask])]), env.nx)
        traces[f"{ds}_normal"] = env.probe(r_norm, c_norm).spectrum.astype(np.float32)
        traces[f"{ds}_novelty"] = env.probe(r_nov, c_nov).spectrum.astype(np.float32)
        for tag in ("artifact_spike", "artifact_read_noise", "artifact_transient"):
            locs = np.argwhere(env.artifact_map == tag)
            rr, cc = locs[0]
            traces[f"{ds}_{tag}"] = env.probe(int(rr), int(cc)).spectrum.astype(np.float32)
    np.savez_compressed(OUT_DIR / "challenge_314_spectral_traces.npz", **traces)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "challenge": "3.14 Active Novelty Discovery vs. Quality Control (mexpsimu)",
        "datasets": list(DATASETS),
        "policies": list(POLICIES),
        "seeds": list(SEEDS),
        "budget_frac": 0.10,
        "all_guard_compliant": all_guard_ok,
        "scope_note": "Simulated QC artifacts injected over recorded mexpsimu SPM cubes and STEM-Bank-26 .dm4 EELS cubes; 0.5*Dc guard limits are model-only bounds.",
        "aggregate_by_policy": agg,
    }
    (OUT_DIR / "challenge_314_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Archive compact tables in docs/challenge_314/
    _write_csv(DOCS_OUT / "challenge_314_summary.csv", summary_rows)
    (DOCS_OUT / "challenge_314_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== AGGREGATE CHALLENGE 3.14 RESULTS ===")
    for pol, d in agg.items():
        print(
            f"  {pol:18s} | F1={d['all_6_f1']:.3f} Prec={d['all_6_precision_pct']:5.1f}% "
            f"OutArtRej={d['all_6_outlier_art_rej_pct']:5.1f}% Waste={d['all_6_wasted_probe_pct']:5.2f}% "
            f"Disc={d['all_6_discovery_recall_pct']:5.1f}%"
        )
    print(f"COMPLETE in {payload['elapsed_seconds']}s -> {OUT_DIR / 'challenge_314_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
