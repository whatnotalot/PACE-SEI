# PACE-SEI | Challenge 3.14 — final audited review candidate

17 December 2026. Base reported by the experiment: `whatnotalot/PACE-SEI@0bf5025e5dbd7c2f0ca4aca169ef03de4acfe166`. This directory is an additive replay extension. No core code is changed. No raw DM4, credentials, unrelated projects or instrument controls are included. Team permission and official scoring requirements must be confirmed before public release. No claim of prize eligibility or hardware validation.

## Start here

- `Challenge_314_Final_Summary.pdf`: updated two-page team-review summary. Supersedes the historical summary in `frozen_gate/`.
- `VIDEO_SCRIPT.md`: updated narration for a challenge submission, subject to team approval.
- `FINAL_AUDIT.md`: evidence, limitations and disposition of the partial AI review.
- `final_evidence/`: original new trial/summary/protocol files, native replay logs, truncated Claude review (unchanged).
- `final_gate_pooled.csv`: independently calculated pooled confusion counts and metrics.
- `frozen_gate/`: original 45-file integrity-checked payload, including frozen 2,925-arm prior audit, source code, synthetic control experiments and earlier documentation. Its README, PDF and video are historical snapshots, not current submission documents.

## Reproduce the checks

From this directory, use the separate PACE-SEI Python environment. `pandas` is needed for the read-only audit. Do not modify frozen source or result files.

```powershell
$py = "$HOME\PACE-SEI-314-Merged\.venv\Scripts\python.exe"
& $py verify_release.py
& $py -m pip install pandas
& $py audit_final.py
& $py frozen_gate/verify_package.py
& $py frozen_gate/test_gate.py
```

For fresh native replay, use `& $py frozen_gate/native_demo.py --preset PTO_BEPS_1d3um --out native_recheck` with mexpsimu 0.1.1. Output directory must not already exist. See `frozen_gate/README.md` for historical controlled-intervention reproduction, merged reader and dataset dependencies. No more broad sweeps required for the present review.

## Claim boundaries

The five-arm recorded-background comparison is our strongest candidate-detection evidence. Original QC-active pooled F1 is 0.4073 (mexpsimu) and 0.7296 (EELS), with controlled narrow injected artifacts; method selection is retrospective. The final 1,080 rows test an idealized selective-control assumption on recorded backgrounds; 156 to 1 accepted injected artifacts is a conditional integration test, not independently learned artifact discrimination. Native replay has no physical truth labels. No confirmed challenge-specific scoring protocol or real selective control. Reference/calibration reads are additional to equal arm budgets; repeated seeds and scenarios are not independent specimens. Do not present abstention as correct classification. Claude review is incomplete (max_tokens); no complete expert sign-off.
