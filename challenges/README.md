# Challenge Extensions Index

This directory archives component-level challenge extensions contributed via team pull requests prior to final integration with the unified team submission package.

- **[`challenge_314_release/`](challenge_314_release/README.md)** *(PR `#3`, Mohamed Othman Ayari)* — Audited Challenge `3.14` corroboration-gate replay study (`calibrated_qc.py`, `corroboration.py`, `FINAL_AUDIT.md`, CSV/JSON trial evidence, and `RELEASE_SHA256.json`).
- **[`challenge_314_window_addendum/`](challenge_314_window_addendum/)** *(PR `#3`, Mohamed Othman Ayari)* — Windowed spatial QC extension (`window_qc.py`, `window_qc_pilot.py`, `validate_spatial.py`).

> **Evaluator Note:** The **primary Challenge `3.14` implementation** now lives directly in the root repository ([`src/novelty_qc_engine.py`](../src/novelty_qc_engine.py), [`src/mexpsimu_adapter.py`](../src/mexpsimu_adapter.py), [`scripts/run_challenge_314_mexpsimu.py`](../scripts/run_challenge_314_mexpsimu.py), and [`docs/challenge_314/`](../docs/challenge_314/challenge_314_summary.json)), while `challenges/challenge_314_release/` and `challenges/challenge_314_window_addendum/` are preserved intact as audited companion stress-test and alternative-scorer (`WindowQC` / fail-closed `corroboration.py`) evidence. Internal `Challenge_314_Final_Summary.pdf`, `frozen_gate/Challenge_314_Summary.pdf`, and `VIDEO_SCRIPT.md` files preserved inside `challenge_314_release/` are archived sub-study drafts superseded by the team's unified 2-page technical summary and demo video.
>
> **Platform Verification Note:** `challenge_314_release/RELEASE_SHA256.json` was hashed on Windows (CRLF line endings), so `verify_release.py` expects CRLF checkouts on macOS/Linux, whereas `frozen_gate/test_gate.py` and `challenge_314_window_addendum/audit_window.py` verify cleanly cross-platform.
