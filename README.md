# `PACE-SEI`: Final 3-Way Synthesis (Physics-Guided Cryo-STEM Active-EELS)

**Integrated, Audit-Grade Synthesis** unifying all three team engineering pillars across the **6-author `PACE-SEI` team** (`2026-12-18`) — clean pure-Python active cryo-EELS acquisition, radiolysis-safe dose gating, and unbiased `PCA8` reconstruction.

---

## Repository & Challenge Map

| Track / Module | Location / Repository | Lead & PR / Notes |
| :--- | :--- | :--- |
| **Core 3-Way `PACE-SEI`** | `src/`, `plugins/edmore/`, `scripts/` | Pure-Python cryo-STEM active EELS core (`pilot_snr_selector.py`, signed `PCA8`, FFT `CumulativeDoseGuard`, `EDMORE` plugins). |
| **Challenge `1.27` (*Trust the Fill*)** | [`src/adaptive_dose/`](src/adaptive_dose/README.md) (`trust_the_fill.py`, `sparse_fill.py`, `fill_vs_tps.py`, `compare_tables.py`) | **Connor Vernachio** (PR `#2`): GP inpainting with per-pixel uncertainty (`matern`, `empirical`, `auto`) — optional Challenge `1.27` transfer module requiring the Miro `stem_masked` dataset. |
| **Challenge `3.14` Unified `3-Gate` Engine (`mexpsimu`)** | [`src/mexpsimu_adapter.py`](src/mexpsimu_adapter.py), [`src/novelty_qc_engine.py`](src/novelty_qc_engine.py), [`scripts/run_challenge_314_mexpsimu.py`](scripts/run_challenge_314_mexpsimu.py), [`docs/challenge_314/`](docs/challenge_314/challenge_314_summary.json) | **Prém Prabhakaran** (mirrored at [`whatnotalot/26SEISTEM`](https://github.com/whatnotalot/26SEISTEM)): **Primary Challenge `3.14` active-loop implementation** — stateless cross-modality 3-Gate Active QC (`BEPS`/`cAFM` + cryo-EELS). |
| **Challenge `3.14` Corroboration-Gate & Window-QC Study** | [`challenges/README.md`](challenges/README.md) (`challenges/challenge_314_release/`, `challenges/challenge_314_window_addendum/`) | **Mohamed Othman Ayari** (PR `#3`): **Audited companion stress-test & alternative spectral-window scorer** (`WindowQC` + fail-closed `corroboration.py` persistent-artifact study across 9 datasets). |

> **Supplementary Information & Extended Benchmarks:** See [`docs/SUPPLEMENTARY_APPENDIX.md`](docs/SUPPLEMENTARY_APPENDIX.md) ([1-page PDF](docs/PACE_SEI_SUPPLEMENTARY_APPENDIX.pdf)) for extended Challenge `3.14` (`mexpsimu`) spatial/physics diagnostics and Connor Vernachio's Challenge `1.27` (*Trust the Fill* GP inpainting) + Pillar 2 `EDMORE` benchmarks.

---

## 1. Unified 3-Pillar Architecture

| Pillar | Lead Contributor & Source Commit | Core Capabilities Integrated | Key Files |
| :--- | :--- | :--- | :--- |
| **1. Radiolysis Physics & Chemistry-Agnostic Core** | **Prém Prabhakaran** (`whatnotalot/PACE-SEI@3e03384`, + signed-`PCA8` & read-noise fixes) | Two-layer chemistry-agnostic JSON profiles (`Li`, `Na`, `unsupervised_pca`), element-specific cryo radiolysis (`C_K/N_K`, `O_K`, `F_K`), `validate_acquisition_plan()` local vs. scan-averaged fluence gate, stateless `pilot_snr_selector.py`, 3,600-run damage-aware benchmark | `src/sei_physics.py`, `src/beam_damage.py`, `src/chemistry_profiles.py`, `src/pace_policy.py`, `src/pilot_snr_selector.py`, `profiles/*.json`, `scripts/damage_aware_scan_benchmark.py` |
| **2. `EDMORE` Cross-Twin Workbench & Binomial-Split Adaptive Suite** | **Connor Vernachio** (`ConnorV97/CV-Mick-Hack-26@1ac580c`) | Native `EDMORE` (`tem_twin` + `sem_twin`) workbench plugins (`95_external_scans.py`, `96_coupled_scan.py`) & `SKILL.md` hardware-twin quirks, pure-Python `dm4_reader.py`, binomial half-split `Replay` (`POOL=0.5`), full-spectrum PCA-gradient steering (`steer.py`, `multipass.py`), 20-seed paired CI statistics | `plugins/edmore/*`, `src/dm4_reader.py`, `src/scan_coupling.py`, `src/adaptive_dose/*` |
| **3. Cumulative Spillover Guard & Regime-Boundary Audits** | **Mohamed Othman Ayari (`Moha`)** (`othmanayari049-wq/Mick-Hack-26@3dc29d8` & `6aa0d48`) + synthesized `CumulativeDoseGuard` | Production-safe `CumulativeDoseGuard` (`FFT` vs. explicit kernel parity `8.88e-15 e⁻/Å²`, reserve-invariant bisection), signed-input `PCA8` fix, $k\sigma^2$ multi-pass read-noise characterization, crossed `964` vs. `1385` regime-reversal & localized-phase counterexamples | `src/cumulative_dose_guard.py`, `src/adaptive_dose/moha_*.py`, `scripts/moha_audits/*`, `docs/moha_audit/*` |

---

## 2. Quickstart & Verification

```sh
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download STEM-Bank-26 cryo-SEI .dm4 sessions
python scripts/download_smoke_data.py

# 3. Run end-to-end 3-way synthesis verification (<5s; exercises all 3 pillars)
python scripts/verify_3way_synthesis.py

# 4. Run full unified vs. Moha v2 crossed benchmark + generate docs figures
python scripts/run_unified_benchmark_and_compare.py
python scripts/plot_unified_benchmark_figures.py

# 5. Run Challenge 3.14 (mexpsimu) Active Novelty vs. QC suite + generate 3.14 figures
python scripts/run_challenge_314_mexpsimu.py
python scripts/plot_challenge_314_figures.py
```

See **[plugins/edmore/SKILL.md](plugins/edmore/SKILL.md)** for `EDMORE` workbench deployment and **[docs/audit/AUDIT_TRAIL.md](docs/audit/AUDIT_TRAIL.md)** for the complete paper-grade provenance and claim-boundary dossier.

---

## 3. Key Verified Findings (`verification_report.json` & Frozen Sweeps)

- **Pre-Flight Local Fluence Gate:** Separates scan-averaged dose from local `2 Å` probe fluence (`397.35 e⁻/Å²` sparse full dwell → `REJECTED`; `11.92 e⁻/Å²` dose-capped → `APPROVED` below `14.11 e⁻/Å²` at `200 kV, 96.3 K`).
- **Cumulative Spillover Guard (`CumulativeDoseGuard`):** Exact FFT vs. explicit pairwise kernel parity (`8.88e-15 e⁻/Å²`), clamping concentrated boundary proposals (`blend_alpha = 0.3620`) so peak upper bound remains `14.1071 ≤ 14.1072 e⁻/Å²`.
- **Signed-Input `PCA8` + SNR-Dependent Regime Boundary (`1%` budget, `3 e⁻` read noise):**
  - On bright `train/id964`, `Low-Dwell Raster + PCA8` reaches `3.91%` full-cube L2 error vs. `40.03%` for `Dose-Capped Poisson` (`58` pts, `2.87%` coverage).
  - On dim `held_out/id1385`, `Dose-Capped Poisson + PCA8` drops error to `35.75%` vs. `52.49%` for `Low-Dwell Raster + PCA8` (`362.90%` raw), demonstrating why acquisition selection must condition on pilot brightness/SNR rather than `(budget, σ_read)` alone.
- **3,600-Run Damage-Aware Held-Out Benchmark (`10%` budget, `50` seeds):** `Variable-Dwell Event + PCA8` achieves `4.48%` full-cube error (`chem_r = 0.944`, `1.94 px` step, `15.3 e⁻/Å²` local peak), ahead of `Low-Dwell Raster + PCA8` (`4.88%`, `chem_r = 0.936`, `1.93 px`) and un-capped sparse schemes (`17.05–21.39%`).

---

## 4. Unified 3-Way vs. Moha `v2` (`6aa0d48`) Benchmark Highlights

Using the stateless pure-physics pilot-SNR selector [`src/pilot_snr_selector.py`](src/pilot_snr_selector.py) ($R_{\mathrm{noise}} = \sigma_e^2/\mu_e$, $f_{\mathrm{read}} = R_{\mathrm{noise}}/(1+R_{\mathrm{noise}}) > 0.90$, zero curve-fitting) together with unbiased signed-input `PCA8` and [`src/cumulative_dose_guard.py`](src/cumulative_dose_guard.py):

- **8-Cell Crossed Head-to-Head (`1%` exposure, seeds `30–32`, 24 trials):**
  - **24/24 oracle-aligned selections** with **`16.28%` mean error** (**`0.0015 pp` mean regret**, `0.0178 pp` max regret), vs. Moha `v2` Config Policy (`23.25%` mean error, `43.23 pp` max regret) and Fixed Raster (`21.40%` mean error, `20.06 pp` max regret).
  - Fixes both failure modes simultaneously: **`3.94%`** vs. `43.50%` (`-39.56 pp`) on bright `id964` (`damage, 3 e⁻`) and **`39.27%`** vs. `55.43%` (`-16.16 pp`) on dim `id1385` (`static, 3 e⁻`).
- **24-Condition 4-Cube × 3-Budget × 2-Noise Damage Sweep (`seed=30`, 72 trials):** **`9.02%` mean error** vs. Fixed Raster `10.28%` and `100%` `CumulativeDoseGuard` compliance (`max_upper_e_a2 = 13.9205 <= 14.0493 e⁻/Å²`; model-only simulation envelope, not hardware-calibrated bounds).
- **Signed-Input vs. Pre-Clipped `PCA8` (`id1385`, `1%` raster):** Eliminates positive half-normal rectification bias, cutting `3 e⁻` error from `186.75%` to **`52.49%` (`-134.25 pp`)** and `5 e⁻` error by **`-235.54 pp`**.

![Head-to-Head Crossed Validation](docs/figures/fig1_unified_vs_moha_v2_crossed.png)
![4-Cube Budget Sweep](docs/figures/fig2_unified_4cube_budget_sweep.png)
![Read-Noise Physics & Signed PCA8 Fix](docs/figures/fig3_read_noise_physics_and_clipping_fix.png)
![Dose Guard & Carbon K-Edge Fidelity](docs/figures/fig4_dose_guard_and_chemical_fidelity.png)

Machine-readable tables and summary JSON are archived in [`docs/benchmarks/`](docs/benchmarks/benchmark_summary.json).

---

## 5. Challenge 3.14 — Active Novelty Discovery vs. Quality Control (`mexpsimu`)

Extends the clean 3-way `PACE-SEI` engine into **Challenge 3.14** via [`src/mexpsimu_adapter.py`](src/mexpsimu_adapter.py) and [`src/novelty_qc_engine.py`](src/novelty_qc_engine.py), running one unified 3-gate active pipeline (`Gate 1`: scale-invariant $f_{\mathrm{hf}}$ read-noise & impulse-spike physics; `Gate 2`: `CumulativeDoseGuard` local fluence cap; `Gate 3`: survey-guided active 1-neighbor spatial coherence) across all 4 official `mexpsimu` SPM presets (`PTO_BEPS_1d3um`, `PTO_BEPS_1d7um`, `PTO_BEPS_3um`, `artificial_defect_cAFM`) and real `STEM-Bank-26` cryo-SEI EELS cubes (`cryo_sei_id964`, `cryo_sei_id1385`) wrapped as `mexpsimu` `.npz` presets (`10%` probe budget, seeds `0–2`):

- **Cross-Modality Precision & Artifact Rejection (`6` datasets × `3` seeds):** `PACE-SEI 3-Gate` improves mean Precision from `38.7%` (`naive_chaser`) and `46.8%` (`single_spectrum_qc`) to **`60.5%`** (**`0.542` mean F1**, **`87.7%` flagged-artifact rejection**; up to **`100.0%`** on `cryo_sei_id1385` and `96.0%` on `PTO_BEPS_3um`), while cutting wasted refinement probes by **`3.4×`** (**`6.59%`** vs. `22.42%` naive and `17.03%` single-spectrum QC). Enforces strict modality-specific safety caps: single-visit tip-wear cap (`max_visits_per_pixel = 1`) on SPM presets and `CumulativeDoseGuard` (`≤ 10.62 <= 14.05 e⁻/Å²` model cap) on STEM-EELS.
- **Smooth Transient Discrimination:** Rejects **`74.7%`** of single-pixel smooth drift/charging transients that defeat single-spectrum filters (`0.5%` rejection without Gate 3).
- **Companion Stress-Test & Window-QC Study (PR `#3`):** Mohamed Othman Ayari's audited companion archive under [`challenges/`](challenges/README.md) (`challenges/challenge_314_release/`, `challenges/challenge_314_window_addendum/`) benchmarks an alternative localized masked-window scorer (`WindowQC`) across 9 datasets and demonstrates via fail-closed `corroboration.py` why broad persistent single-pixel artifacts require spatial corroboration or explicit `unresolved` abstention pending an independent physical control.

![Challenge 3.14 Spatial Behavior Across SPM & Cryo-STEM EELS](docs/figures/fig1_314_novelty_vs_qc_spatial_maps.png)
![Challenge 3.14 Quantitative Benchmark Across All 6 Datasets](docs/figures/fig2_314_classification_and_efficiency.png)
![Challenge 3.14 Cross-Modality Physics Diagnostics](docs/figures/fig3_314_cross_modality_generalization.png)
![Real Recorded Spectra & Quality-Control Artifact Signatures](docs/figures/fig4_314_real_spectra_and_artifacts.png)

Archive: [`docs/challenge_314/challenge_314_summary.csv`](docs/challenge_314/challenge_314_summary.csv) · [`challenge_314_summary.json`](docs/challenge_314/challenge_314_summary.json)

---

## 6. Official Authors (`PACE-SEI`)

| Author | Affiliation | Profiles / Handles | ORCID |
| :--- | :--- | :--- | :--- |
| **Prém Prabhakaran** | Department of Advanced Materials and Chemical Engineering, College of Life Science and Nano Technology, Hannam University | GitHub: [`whatnotalot`](https://github.com/whatnotalot) ([`PACE-SEI`](https://github.com/whatnotalot/PACE-SEI), [`26SEISTEM`](https://github.com/whatnotalot/26SEISTEM)) | [`0000-0003-4037-2207`](https://orcid.org/0000-0003-4037-2207) |
| **Clement Scott** | School of Engineering and Materials Science, Queen Mary University of London | [LinkedIn](https://www.linkedin.com/in/clement-scott/), GitHub: [`Bunmi-03`](https://github.com/Bunmi-03) | [`0009-0005-3137-8123`](https://orcid.org/0009-0005-3137-8123) |
| **Mohamed Othman Ayari** | Department of Computer Engineering, Qatar University | [LinkedIn](https://www.linkedin.com/in/mohamed-a-a3286b260/), GitHub: [`othmanayari049-wq`](https://github.com/othmanayari049-wq) ([`Mick-Hack-26`](https://github.com/othmanayari049-wq/Mick-Hack-26)) | [`0009-0003-6565-630X`](https://orcid.org/0009-0003-6565-630X) |
| **Dawit Hailu** | Material Science Imaging, Helmholtz-Zentrum Hereon; Department of Physics, Christian-Albrechts-Universität zu Kiel | [LinkedIn](https://www.linkedin.com/in/dawitstranger/), GitHub: [`daveabiy`](https://github.com/daveabiy) | [`0009-0008-6817-2219`](https://orcid.org/0009-0008-6817-2219) |
| **Connor Vernachio** | Department of Materials Science and Engineering, Center for Advanced Materials and Manufacturing (CAMM), University of Tennessee, Knoxville | [LinkedIn](https://www.linkedin.com/in/connor-vernachio-632495162/), GitHub: [`ConnorV97`](https://github.com/ConnorV97) ([`CV-Mick-Hack-26`](https://github.com/ConnorV97/CV-Mick-Hack-26)) | [`0009-0004-2142-7879`](https://orcid.org/0009-0004-2142-7879) |
| **Jordi J. H. Weingard** | Department of Materials, University of Manchester | GitHub: [`Jordi-W`](https://github.com/Jordi-W) | [`0009-0006-9078-9915`](https://orcid.org/0009-0006-9078-9915) |
