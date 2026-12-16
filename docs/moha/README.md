# PACE-SEI | Acquisition and validation contribution (Moha)

**Start here.** Independent contribution on top of the team repository; static replay and conditional synthetic modeling, not a hardware-qualified controller. The original 12 research scripts are preserved, including the superseded `moha_live_twin_audit.py` (use v2 for the live audit). No upstream source patch or physical calibration is claimed.

## Reproduce the latest trajectory benchmark

Follow the upstream README setup, including Python 3.11/3.12, `uv`, and all three development DM4 files in `data/train/`. The original Windows environment used Python 3.11.9; the recorded Python lockfile is included as provenance. The team setup entry point is `python scripts/setup_team.py`; inspect the original README before running it. Node/TEM-view is not required for this static benchmark. Raw datasets and virtual environments are not part of this contribution.

From the repository root in PowerShell:

```powershell
$py = '.\mcp\dtmicroscope-mcp\.venv\Scripts\python.exe'
& $py scripts/moha_trajectory_comparison.py --synthetic --seeds 42 --out-dir results/moha_validation/reproduce_trajectory_smoke
$seeds = @(3,7,42,101,2026) + @(1000..1044)
& $py scripts/moha_trajectory_comparison.py --training 936 945 964 --seeds $seeds --out-dir results/moha_validation/reproduce_50seeds
```

Use a new output directory for each run (the script refuses to overwrite). A synthetic run is a smoke test, not empirical validation. The 50-seed run uses 3 sessions × 9 methods × 50 seeds × 2 reconstruction variants = 2,700 evaluations, including the original five seeds. These are simulation evaluations, not independent specimens. Each session has equal weight in the ranking. `protocol.json` records algorithm definitions, data/code hashes and package versions. PNG panels show example reconstructions/paths, not an ensemble-average image.

## Latest completed comparison (50 seeds, nominal 10% full dwell budget)

| Method | PCA8 mean relative cube L2 (%) | PCA8 mean map NRMSE | Mean step (px) |
|---|---:|---:|---:|
| Low-Dwell Raster | 5.22091 | 0.00208209 | 1.8971 |
| Variable-Dwell Event | 5.41136 | 0.00174864 | 2.4378 |
| Uniform Grid | 22.93832 | 0.07928980 | 5.3983 |
| Interlaced Leapfrog | 22.93832 | 0.07928980 | 25.1815 |
| Poisson-Disk (Blue) | 24.20630 | 0.08391743 | 17.2785 |
| Lissajous Curve | 24.98563 | 0.08918456 | 7.3635 |
| GP-UCB Adaptive | 26.21502 | 0.09389955 | 8.2803 |
| Random Sub-Sample | 26.63729 | 0.09435057 | 17.1004 |
| Archimedes Spiral | 28.07980 | 0.09737505 | 3.6591 |

Source: local 50-seed `ranking.csv` terminal output. The ranking is unchanged from five seeds. Raw Variable-Dwell Event has the best integrated-map NRMSE overall (0.00156229). PCA8 low-dwell raster is the best mean full-cube reconstruction in this comparison. The independent methods are proxies, not verified reproductions of teammates' algorithms. Grid and leapfrog use the same coordinates with different order; static replay is order-invariant. No temporal radiolysis, spillover, flyback, detector read-noise calibration, or physical trajectory dynamics were included. The assumed full-dwell local fluence of 100 e-/A² and cap 0.9 Dc are separate from the 397.35 e-/A² TEM-view scenario. Only the two dense methods satisfied the assumed 100 e-/A² constraint across all runs. This is not a measured damage threshold.

## Evidence and future work

The `evidence/` subdirectory is a curated copy of local run outputs. Original scripts expect results under `results/moha_validation/`; if reproducing frozen evaluation, restore the original training files and manifest into their corresponding runtime locations, without altering byte contents. Frozen evaluation checks source hashes and exact dependency versions, so checkout line-ending conversion or a different environment can cause an intentional verification failure. Do not bypass those checks. Full local traces and raw outputs can be exchanged separately if necessary.

Next questions: low-count sessions 1385/1422 at 1–5% budgets, explicit read-noise sensitivity, cumulative/spatial damage model with order sensitivity, dose-capped closed-loop adaptive policy with PCA8, portable chemistry/instrument profiles, comparison with teammates' inpainting and trajectory implementations. No claim that these extensions have been completed. Both low-count sessions have previously been examined; new tuning on them is exploratory.

---

# PACE-SEI — Moha's validation notes

Status: 16 December 2026. Draft for local research consolidation; not a submission or a claim of validated microscope safety.

## Scope and reproducibility

Team base commit: `d293f935a253ee201df5e2a5620c114f8a9b0035`.
TEM-view revision: `24edba1afa176b804c26f479ba1a11b149ae435e`; isolated dependency lockfile updated, npm audit reported zero vulnerabilities. This is not a comprehensive security guarantee.
Frozen policy SHA-256: `534ce2f190f774c689bf36f4aacd36a5b7e0bf1612f97fa0d8e79ad4f84f0b99`.
Training sessions: 936, 945, 964. Reserved in personal development: 1422 (team-wide prior access unknown). Exploratory replication: 1385 (previously reported by team). Five simulation seeds: 3, 7, 42, 101, 2026. Primary metric: relative full-cube L2, equally weighted across training sessions. Primary frozen policy: all spatial positions, approximately 10% full-dwell equivalent, PCA8 fitted on acquired spectra. Detector gain estimated from each full reference as a simulator parameter; not independently measured. The recorded full-dose cube is a reference, not a pristine specimen.

## Results

| Session | Dense raw cube L2 | Dense PCA8 cube L2 |
|---|---:|---:|
| 936 | 0.1419270070 | 0.0845068114 |
| 945 | 0.0488545661 | 0.0300294118 |
| 964 | 0.0699189699 | 0.0421127962 |
| 1422 | 0.3424172482 | 0.1595338271 |
| 1385 | 0.4600122274 | 0.2208629790 |

Mean training primary relative L2: 0.0522163398. Reserved 1422 integrated-map NRMSE 0.0210795, r=0.9991879; exploratory 1385 NRMSE 0.0560093, r=0.9983877. The 40%-coverage PCA8 alternative on 1385 achieved cube error 0.2115123, lower than the frozen primary; no post-evaluation policy change. The oxygen/fluorine window errors and local spectral metrics prevent claiming universal chemical fidelity. Noise seeds quantify simulator variability, not independent biological/material specimens.

DTMicroscope native spectral parity: five positions per training session, maximum absolute difference about 5e-7, consistent with six-decimal serialization. Standalone/live coarse-gradient at 15% differed by one location: offline-only (11,12), live-only (10,13); rounding reproduced live selection and NRMSE (0.054104778 versus 0.053284763). No upstream patch applied.

## Live physics smoke

Both MCPs ran successfully in `live_twin_v2`. TEM-view generated finite STEM image (224 x 224), probe (128 x 128), EELS spectrum (2048), and map (128 x 128) for the 920-atom synthetic structure. The EELS edge identifier returned no detected edges: numerical output integrity does not establish chemical validity. The synthetic reconstruction demonstration labeled 15% used 121/1024 positions (11.8164%).

At 200 kV, 96.3 K, 1 pA, 200 microseconds, 100 nm square FOV, 32 x 32 grid and assumed 2 angstrom disk probe, the full raster has scan-average 1.2783 e-/A^2 and local 397.3468 e-/A^2. Ten percent sparse full dwell has scan-average 0.1278 and the same local 397.3468. Dense 10% dwell has scan-average 0.1278 and local 39.7347. The modeled organic critical fluence is 28.2143. The local ratios are approximately 14.083 and 1.408 respectively: neither reduced-exposure strategy satisfies a 0.9 local cap in this specific scenario. Under the disk-probe model, maximum dwell is about 12.78 microseconds (6.39% of 200 microseconds). The critical fluence is a characteristic damage scale, not a no-damage threshold. The model gives q=1-exp(-0.9)=0.5934 at the 0.9 cap.

The frozen empirical replay instead assumes full-dwell local fluence 100 e-/A^2. Do not conflate these different operating scenarios. ID945 metadata records 200 kV and approximately 19.98 ms detector exposure, but probe current and size are zero placeholders and specimen temperature and actual beam-on dwell are unknown. No actual local dose or damage reduction can be asserted. The cumulative synthetic damage module is a conditional model extension, not a dynamic material validation on real data.

## Full frozen-policy MCP replay (final integration test)

The training-only ID945 replay completed with exit code 0. It acquired all 768 native-resolution spectra (24 x 32 x 2048), spending exactly 77 full-dwell-equivalent units (10.0260417% of full exposure). The separate TEM-view scenario (full-dwell local fluence 397.3468 e-/A^2) was rejected before acquisition: local ratio 1.41198455 exceeded the specified 0.9 cap. The hypothetical 100 e-/A^2 replay scenario was permitted (ratio 0.35535320). This is a software feasibility check, not hardware protection.

| Metric | Raw live replay | PCA8 live replay |
|---|---:|---:|
| Integrated-map NRMSE | 0.00199450122309 | 0.00256263261652 |
| Integrated-map Pearson r | 0.999935931662 | 0.999893392730 |
| Relative cube L2 | 0.04881217588984 | 0.03001009752473 |
| Local O K median relative net L2 | 0.43765983635 | 0.30235722808 |
| Local F K median relative net L2 | 0.95077142232 | 0.66629603241 |

Relative cube-error reduction from PCA8: 38.5192%. PCA worsened the integrated-map NRMSE and all four raw spectral-window NRMSEs in this replay, despite improving local median net spectral L2 for C, O and F. Maximum absolute native thinned spectral difference against matched offline replay: 4.9999977e-7. Raw map NRMSE difference: 1.0680e-13; PCA8 cube L2 difference: 5.0948e-13. The integration seed is 42 with a matched per-pixel seed construction distinct from the original frozen trial RNG streams. No new reserved evaluation or policy modification occurred. Frozen-policy SHA-256 remained unchanged.

The original local snapshot contained 114 hashed files, all independently rechecked with zero SHA-256 mismatches according to the terminal log. The later trajectory experiments are separate additions; this handover is not that original snapshot.

## Evidence to preserve

- `results/moha_validation/final_training/` (150 evaluations, protocol, ranking, plans)
- `results/moha_validation/frozen_policy.json`
- `results/moha_validation/reserved_id1422/` and `exploratory_id1385/` (50 evaluations each)
- `results/moha_validation/mcp_bridge/`, `selection_parity/`, `mcp_parity_id945/`
- `results/moha_validation/dynamic_damage/`, `spectral_dose_audit/`, `adaptive_id*/`, `equal_dose*/`, `gp_*/`
- `results/moha_validation/live_twin_v2/`, isolated audit JSON and dependency lockfile
- `results/moha_validation/final_policy_bridge/report.json` (full live policy replay and matched offline metrics)
- `scripts/moha_*.py`, original source commit, Python dependency lock

Remaining limitations: no physical damage calibration, no validated forward chemical edge identification, no closed-loop coupling of the empirical replay and physical damage in an actual instrument, no verified access to Connor's fork. Do not claim these completed. Keep all reserved results and frozen code unchanged. Any future tuning must be designated exploratory and validated on new data.
