# Challenge 3.14 — masked-window candidate: recorded-data addendum

**Decision: pass the predeclared narrow-artifact gate; retain as an optional candidate, not a replacement for the submitted QC policy or corroboration gate.** Broad and ambiguous persistent-artifact stress tests worsen. No physical-discovery or hardware-validation claim. This addendum supplements PR #3, not its frozen release.

## Independent audit
- 1,170 evaluation arm-runs (720 mexpsimu; 450 EELS), 585 matched pairs, nine previously used recorded backgrounds and fresh seeds (1480–1489; 1500–1504).
- 304,000 logged replay calls including shared reference, calibration and evaluation measurements. EELS array replay is not a physical acquisition. 176 logical evaluation reads per arm (128 scout + 48 repeat); 128 reference reads and 1–4 separate 128-position calibration blocks are additional.
- ZIP CRC, complete paired keys, budgets, confusion counts, summary counts and all 11 distinct source SHA-256 values verified. Six shared baseline/dependency source files also byte-match the earlier audited release. Raw recorded data were not independently reopened, and recorded-data re-execution was not performed in this audit.
- Thresholds were calibrated with injected labels on separate positions, targeting 2% overall FPR. Same physical datasets as earlier work: fresh splits/seeds, not new independent specimens or blind cross-specimen transfer. Ground truth is injected novelty/artifacts, not expert-verified physical novelty.

## Narrow-artifact results (pooled by modality)
| Modality | Metric | QC-active | Window QC |
|---|---|---:|---:|
| mexpsimu | F1 | 40.82% | 51.83% |
| mexpsimu | Recall (scout) | 29.11% | 40.26% |
| mexpsimu | FPR | 1.93% | 2.16% |
| mexpsimu | Artifact accepts | 97/1920 | 40/1920 |
| EELS | F1 | 72.75% | 79.17% |
| EELS | Recall (scout) | 65.42% | 76.33% |
| EELS | FPR | 2.06% | 2.36% |
| EELS | Artifact accepts | 166/1200 | 50/1200 |

Both modalities pass the predeclared narrow-scenario rule: higher pooled F1; overall FPR increase below 0.5 percentage points; artifact-specific acceptance decreases. Total narrow-artifact accepts 263 to 90 (65.78% relative reduction). F1 = 2TP/(2TP+FP+FN); recall = TP/(TP+FN); FPR = FP/(FP+TN). Artifact acceptance = accepted injected artifact count / injected artifact count.

## Limitations and stress tests
F1 improves on six of nine individual datasets in narrow tests. All five EELS datasets improve; only PTO 1.7 µm improves among four mexpsimu datasets (29.52% to 77.64%). PTO 1.3 µm, PTO 3 µm and artificial-defect cAFM degrade. At 16% noise, pooled EELS F1 drops from 70.17% to 58.84%. Broad-artifact acceptance increases from 35.00% to 50.31% in mexpsimu and 78.50% to 89.83% in EELS. Ambiguous-artifact acceptance increases from 29.53% to 41.15% in mexpsimu and 68.42% to 77.17% in EELS. Higher F1 in some stress conditions does not compensate for worse artifact rejection. Do not select models retrospectively by test dataset or noise level and present that as validation. Retain unresolved/abstention decision in the original gate. Combining the new candidate with that gate has not been validated.

## Reproduce / review
`python audit_window.py recorded_window eels_window` from this directory audits recorded-data evidence. Earlier synthetic pilot, final synthetic tests and exact code are preserved; original README and SHA256.json apply to the original candidate payload. `ADDENDUM_SHA256.json` covers the complete addendum, excluding itself. No changes to the prior release or public PR were made by this audit. Use optional candidate for review and future physically grounded validation, not automatic deployment.
