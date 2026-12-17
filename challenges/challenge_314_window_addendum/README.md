# PACE-SEI Challenge 3.14 — experimental masked-window candidate

**Separate experiment, not an update to PR #3.** Existing frozen QC and corroboration gate remain the recommended research release until prospective recorded-data comparison. No physical novelty ground truth is provided by these injected-label tests. No hardware safety claims. No raw data or unrelated project code is bundled.

## Rationale
Original QC-active uses rank-3 PCA across the entire spectrum. Normal variation in switching curves can obscure localized departures. The new candidate bins the signed sequence into 32 bins and uses ridge regression to predict overlapping 4- and 8-bin windows from bins outside the window and its immediate boundary. Reference-only leave-one-out residual scatter and propagated noise scale standardize the deviations. A confirmation needs distributed same-sign support in at least 75% of one window on both independent reads. Reference-calibrated despiking and repeat disagreement suppress isolated glitches. There are no feature-location-specific masks or class-dependent parameters. This is a broad-shape prior: genuine narrow changes may be missed and broad persistent artifacts remain fundamentally ambiguous. Preserve the earlier gate's abstention when independent control evidence is absent.

## Development history and evidence
Pilot seeds 1400–1409, two synthetic background families, 360 strategy runs: the original average-window candidate improved hysteresis-mock narrow-artifact F1 (0.0530 -> 0.8314) but degraded smooth mock (0.1935 -> 0.1785) and accepted nearly all narrow artifacts on the hysteresis mock. Preserved in `pilot_results/`, exact source snapshot in `pilot_snapshot/`. The revised distributed-support candidate was tested on fresh seeds 1440–1449, both families, 360 strategy runs. Results in `mock_results/`.

| Narrow-artifact synthetic background | Baseline F1 | Candidate F1 | Baseline FPR | Candidate FPR | Baseline/candidate artifact acceptances |
|---|---:|---:|---:|---:|---:|
| Heterogeneous smooth | 27.64% | 64.76% | 2.23% | 1.88% | 9/25 out of 480 |
| Switching/hysteresis-like | 5.24% | 88.89% | 2.29% | 2.23% | 14/56 out of 480 |

Candidate broad-artifact acceptances: 338/480 smooth, 468/480 hysteresis; ambiguous-artifact acceptances 274/480, 435/480. This is unacceptable as independent physical classification; do not interpret F1 in these stress conditions as successful artifact discrimination. Equal overall FPR does not imply equal artifact-specific rejection. Mocks are not official data. Both synthetic families use the existing injection generator and are not evidence of transfer to other novelty morphologies. Calibration/test positions disjoint per seed; noise and artifact scenario reuse matched positions; repeats on the same recorded dataset are not independent specimens.

## Fresh recorded-data test (no further tuning)
Run `compare_window.py --mode mexpsimu --seeds 1480 1481 1482 1483 1484 1485 1486 1487 1488 1489 --out recorded_window` using mexpsimu==0.1.1. Four datasets x ten seeds x three noise levels x three scenarios x two arms = 720 evaluation rows. Run `compare_window.py --mode eels --root <merged-repo> --seeds 1500 1501 1502 1503 1504 --out eels_window` for 450 rows across five datasets. Both arms use 128 scout + 48 repeat = 176 logical evaluation reads; shared reference and independent calibration overhead is logged. Target calibration FPR 2%, using same reference and injections as the frozen comparison. The actual simulator package and DM4 files are not bundled. Local Windows run required. No API keys or Claude requests needed.

## Predeclared review rule
Compare the candidate to the baseline rerun on exactly the same new seeds, not historical 40.73%/72.96% numbers. Consider a narrow-scenario improvement only if pooled F1 increases and FPR stays within +0.5 percentage points in each modality. Inspect all nine individual datasets and artifact-specific acceptances: if the latter increase by more than 2 percentage points in either modality, do not promote as a QC replacement, even if F1 increases. Broad/ambiguous stress conditions must continue to be reported separately and must not be claimed as physical discovery. A passing comparison only supports the stated injected-label benchmark; human review and physical controls still required. Freeze the candidate and criteria before recorded testing. No change to existing pull request unless results justify it and team approves.

## Audit
`python audit_window.py mock_results` and `python audit_window.py pilot_results --source pilot_snapshot` independently verify trial count, matched arms, confusion counts and source hashes. `python audit_window.py recorded_window eels_window` audits local evidence. Reference overhead is additional to evaluation budgets. Use explicit seeds as listed above. Dependencies already present in merged PACE-SEI venv (numpy, scipy, scikit-learn, pandas, mexpsimu). No Git action performed.
