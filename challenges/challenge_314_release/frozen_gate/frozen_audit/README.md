# PACE-SEI — Challenge 3.14 recorded-background validation audit

**Research candidate only.** This report audits the uploaded validation evidence, not physical ground truth or official prize eligibility. No new experiment, GitHub push, API review, or raw-data transfer was performed in this audit. The base commit reported by the experimental protocols is `whatnotalot/PACE-SEI@0bf5025e5dbd7c2f0ca4aca169ef03de4acfe166`.

## Main conclusion
Select the original QC-active method (`qc_active`) as the candidate for subsequent evaluation; retain all negative results. It ranks first by pooled scout F1 in every one of the nine recorded datasets under narrow-artifact injections, among the five tested strategies. This is a retrospective selection using the available recorded-background evaluation, not a new independently validated selection rule. The spatial method failed to transfer from smooth synthetic backgrounds. The original method uses a reference PCA model, broad residual scoring, roughness penalty and active repeat confirmation. Its repeat-confirmed outputs are **candidate persistent anomalies**, not verified physical discoveries. Unselected locations are unconfirmed, not scientifically established normal locations.

## Pooled metrics (narrow-artifact injections)

| Method | mexpsimu F1 | EELS F1 |
|---|---:|---:|
| Random confirmation | 0.2136 | 0.3905 |
| Raw novelty | 0.1311 | 0.2583 |
| Original QC-active | 0.4073 | 0.7296 |
| Robust covariance QC | 0.0449 | 0.3778 |
| Spatial QC | 0.0548 | 0.2320 |

Original QC-active confusion counts: mexpsimu TP=558, FP=262, FN=1362, TN=13178; EELS TP=788, FP=172, FN=412, TN=8228. F1 = 2TP/(2TP+FP+FN); pooled precision = TP/(TP+FP); scout recall = TP/(TP+FN); FPR = FP/(FP+TN). All numbers are recomputed from supplied trial CSVs. The target 2% FPR was empirical calibration, not a guarantee.

## Stress tests and limitations

| Scenario | mexpsimu QC-active F1 | EELS QC-active F1 | mexpsimu artifact acceptance | EELS artifact acceptance |
|---|---:|---:|---:|---:|
| Narrow | 0.4073 | 0.7296 | 5.00% | 13.50% |
| Broad | 0.3394 | 0.5357 | 33.54% | 78.75% |
| Ambiguous | 0.3502 | 0.5613 | 28.28% | 67.58% |

In the ambiguous stress case the novelty and artifact labels share the same injected feature distribution. Repeated spectra alone cannot in general distinguish these classes. For a real decision system, persistent unresolved candidates require independent corroboration (e.g. instrument-state evidence, a different measurement channel, or an independently validated controlled acquisition change). Do not relabel these retrospective counts as verified discoveries. The narrow injection is deliberately a narrow peak at a different spectral location than the broad novelty injection; performance is conditional on the constructed perturbation family. Calibration uses labeled artificial perturbations, known injected noise, and a recorded reference without added noise. Native background spectra may already contain physical features or artifacts; these are not annotated physical labels. EELS uses signed 128-channel binned data and normalized arbitrary injected intensity noise, not calibrated electron noise or a dose-limited challenge run. No dose or instrument safety claim follows from these results.

## Accounting and integrity
- 1,800 mexpsimu strategy rows, 360 matched conditions, 40 dataset/seed pairs; 1,125 EELS strategy rows, 225 matched conditions, 25 dataset/seed pairs. Five arms per condition. The nine datasets and reused locations/conditions do not constitute 2,925 independent specimens. Artifact scenarios share test positions; repeated seeds may overlap spatially.
- Evaluation budget is 128 scout + 48 repeat = 176 reads per arm. Additional 128 reference reads per seed and one or four 176-read calibration blocks per noise setting per standalone arm; for a first standalone test condition total reference + calibration + evaluation is 480 or 1,008 logical reads. Shared references and first reads reduce actual replay calls in the harness. No physical acquisition time or savings is inferred.
- Recorded simulator protocol reports 314,240 API calls; EELS protocol reports 179,840 array replay calls. These include shared references/calibration and stress cases.
- ZIP CRC passed; 585 complete matched five-arm conditions, zero duplicate rows, valid confusion counts and identical arm budgets. All 405 aggregate rows recompute to within 1e-12. All seven distinct locally available extension source hashes match protocol declarations; the merged `dm4_reader.py` hash and five DM4 hashes are recorded but not independently checked against raw local files in this audit.
- `audit_evidence.py` independently recalculates aggregate tables and validates the archived rows and available source hashes. Requires pandas and numpy; `python audit_evidence.py`. The `source/` folder preserves the exact supplied extension code; replay requires mexpsimu 0.1.1 or access to the pinned merged repository/data as applicable. Run from a separate working copy; do not overwrite shared core modules. See the original protocol and script arguments.

## Suggested submission wording
On nine recorded microscopy backgrounds with controlled artificial spectral perturbations, QC-guided repeat confirmation outperformed four tested alternatives in the narrow-artifact benchmark at identical scout/repeat budgets. Pooled F1 was 0.407 on four mexpsimu presets and 0.730 on five EELS datasets, versus 0.131 and 0.258 for raw novelty respectively. Broad persistent artifacts remain an identifiability limitation. These are replay candidate-detection results, not physical-novelty classification validation. Official challenge-specific ground truth and scoring requirements still need confirmation.
