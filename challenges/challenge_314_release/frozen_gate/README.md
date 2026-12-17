# PACE-SEI | Challenge 3.14: selective novelty discovery and quality control

Review candidate based on `whatnotalot/PACE-SEI@0bf5025e5dbd7c2f0ca4aca169ef03de4acfe166`. This is an additive replay extension, not a replacement for the merged acquisition or dose-control modules. No raw data, instrument control or private unrelated projects are included. No publication or API review has been performed.

## What is actually established

The original QC-active method is the strongest *retrospectively selected* candidate in the frozen 2,925-arm evaluation. On four mexpsimu and five PACE-SEI EELS recorded backgrounds with injected narrow artifacts and synthetic novelty, pooled scout F1 is 0.4073 and 0.7296, respectively (raw novelty: 0.1311 and 0.2583; random confirmation: 0.2136 and 0.3905). See `frozen_audit/README.md`, `frozen_audit/evidence/`, and `frozen_audit/audit_evidence.py`. Performance is not a measure of true physical novelty. All five strategies use 176 logical evaluation reads (128 scouts + 48 repeats); references and labeled calibration are extra. The nine recorded backgrounds are not 2,925 independent specimens. Normalized EELS perturbations are not calibrated electron noise or an EELS dose model. Broad and ambiguous artifact results remain visible; original QC-active is not universally superior. See source/protocols for details.

The new `corroboration.py` layer accepts registered pairs, a calibration threshold and optional independent controlled measurement. It does not infer the validity of an intervention from test labels or from a repeated spectrum. No control or an invalid control yields `unresolved` for persistent candidates; low repeat score yields `not_confirmed`, not a proof of absence. `control_sensitive` indicates changed response under the validated control, not definite artifact identity. `corroborated_candidate` remains a candidate, not ground truth. Unselected positions remain unconfirmed. The valid-control contract must be demonstrated separately for a real experiment, with matched registration and a specimen-preserving selective intervention. The current code is an offline replay prototype, not a hardware controller.

## New proof-of-concept: matched controls

`mock_gate/` contains 720 strategy rows: 30 synthetic scenes (seeds 1100-1129) × 3 noise levels × 4 scenarios × 2 arms. The scenarios share first/second observations; baseline results are repeated across scenario labels. All evaluation arms receive 224 logical reads (128 + 48 + 48). Per seed: 128 reference reads; 1 or 4 separate 224-read calibration blocks per noise setting; distinct within-seed reference/calibration/test locations. No-effect, partially selective, and confounded interventions are declared invalid, so the gate abstains. The fully selective intervention is an *idealized simulated* attenuation of injected artifact features to zero while preserving injected novelty. It is NOT a mexpsimu setting and is not validated in hardware. All injected novelty and artifact broad features have the same distribution before intervention. The scenario-level known control validity is a constructed assumption, not learned by the algorithm. Neither arm knows the test labels for scoring; the synthetic simulator uses them to construct measurements. Reference PCA and pair/contrast thresholds are estimated in separated calibration locations; labeled artificial perturbations enter the pair-score calibration. The contrast threshold uses the 95th percentile of unchanged calibration repeats; it is not a statistical guarantee.

For the idealized selective scenario pooled across noise and seeds, repeat-only versus gate: TP 70 vs 70, FP 102 vs 42, FN 1370 vs 1370, artifact acceptances 60 vs 0 of 1440 injected artifacts. Precision 40.70% vs 62.50%, recall 4.86% for both; pooled F1 8.68% vs 9.02%. Equal TP counts do not establish identical individual true positives. The gate removes the specific modeled artifact in this constructed test, not all false positives. Low recall and the reliance on a known selective intervention limit this result. Invalid-control scenarios are not competitive binary-classifier scores; zero acceptance is abstention, not accuracy. `mock_gate/protocol.json` records shared actual reads, hashes, seeds and scenario assumptions.

`native_demo.py` is a no-injection replay path. It uses 128 reference spectra, 16 repeat noise checks, 176 calibration reads, and 176 evaluation reads, 496 total. The nominal calibration set can itself contain anomalies. Native replay is deterministic; measured repeat differences are not a calibration of real detector noise. Candidate selection uses only observed data and records every acquisition. With no validated selective control it reports unresolved candidates, not physical ground truth. The mock test produced 2 unresolved, 46 not confirmed, 80 unconfirmed positions and exactly 496 reads. Actual mexpsimu native-demo execution is pending locally. The previously completed 2,925-arm recorded benchmark is distinct from this new demonstration. Six unit tests passed (`test_gate.py`).

## Quickstart (Windows, existing merged checkout)

Use a separate local folder `challenges/challenge_314_final_gate` under the merged repo. Activate its already installed `.venv` by using the full Python executable. Do not extract over the previous challenge directories. No pip reinstall required if numpy, scipy, sklearn, pandas, and mexpsimu 0.1.1 are available. `pandas` is needed only by the frozen audit.

```powershell
$root = "$HOME\PACE-SEI-314-Merged"
$py = "$root\.venv\Scripts\python.exe"
$dest = "$root\challenges\challenge_314_final_gate"
Set-Location $dest
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
& $py test_gate.py
& $py native_demo.py --preset PTO_BEPS_1d3um --out native_recorded
& $py validate_gate.py --mode mexpsimu --out recorded_gate --seeds 1100 1101 1102 1103 1104
& $py validate_gate.py --mode eels --root $root --out eels_gate --seeds 1105 1106 1107 1108 1109
```

Do not overwrite existing result folders; choose a new output name if rerunning. The latter two commands test artificial controlled interventions on recorded backgrounds (480 and 600 strategy rows planned); neither verifies physical novelty or a real controllable artifact. The EELS adapter uses the merged DM4 reader and preserves signed 128-channel bins; no electron-dose comparison or live acquisition claim. Native demo requires no labels. Send only the three new result directories, not raw datasets or your environment. If time is limited, prioritize native demo and review; do not repeat the old 2,925 runs.

## Review and public submission gate

- Obtain exact official 3.14 data, scoring, acceptable abstention rules and whether any independent control or physical labels exist. No confirmation from the organizers has been received. The official site requires one form per team per challenge, public code link, 1-2 page summary and ~2-minute video: https://kaliningroup.github.io/mic_hackathon_3/submissions/ . Deadline Dec 17 2026 23:59 EST (Dec 18 07:59 Doha).
- Send only extension code and aggregate metrics to Claude if authorized; `REVIEW_PROMPT.md` is a review prompt for this package, not a completed review. Claude has not been called. AI review is not peer review.
- Review the 3.14 extension with Prém; no main-branch modifications, raw data uploads, private repository visibility changes, or direct public pushes. Publish only approved challenge files to a review branch and let Prém decide how to integrate. Public code must be accessible at the submitted revision. Preserve the frozen audit and negative results.
- Literature: Bulanadi et al., *Beyond Optimization: Exploring Novelty Discovery in Autonomous Experiments*, ACS Nanoscience Au (2026), doi:10.1021/acsnanoscienceau.5c00106. Chowdhury et al., *Quality-Controlled Active Learning via Gaussian Processes for Robust Structure-Property Learning in Autonomous Microscopy*, arXiv:2603.29135 (preprint). The latter uses physics-informed SHO-fit quality control on BEPS; our current general-purpose residual gate is not a reproduction of that method. Simulator: https://pypi.org/project/mexpsimu/ .
