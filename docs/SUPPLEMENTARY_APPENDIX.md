# Supplementary Information & Appendix: Challenge 3.14, Challenge 1.27 & Pillar 2 Benchmarks

> **Print-Ready 1-Page PDF Version:** [`PACE_SEI_SUPPLEMENTARY_APPENDIX.pdf`](PACE_SEI_SUPPLEMENTARY_APPENDIX.pdf)  
> **Primary 2-Page Submission Paper:** Google Doc (`1YESNMJtWBLXwuQZJpVIhryPwJhhKtLCxjsb-E8_Sfe0`) · **Code:** <https://github.com/whatnotalot/PACE-SEI>

---

## S1. Extended Benchmarks — Challenge 3.14 (*Active Novelty Discovery vs. Quality Control*, ORNL `mexpsimu`)

We evaluate real-time outlier discrimination for **Challenge 3.14** across all 6 `mexpsimu` datasets: the 4 official ORNL SPM presets (`PTO_BEPS_1d3um`, `PTO_BEPS_1d7um`, `PTO_BEPS_3um`, `artificial_defect_cAFM`) and 2 wrapped `STEM-Bank-26` cryo-SEI EELS cubes (`cryo_sei_id964`, `cryo_sei_id1385`). Below, **Figure S1a** maps spatial probe allocation and artifact rejection, **Figure S1b** plots the scale-invariant Gate 1 / Gate 3 decision plane, and **Figure S1c** displays real recorded spectra spanning 13 orders of magnitude (`10⁻⁹ A` to `10⁴ e⁻`).

![Challenge 3.14 Spatial Behavior Across SPM and Cryo-STEM EELS](figures/fig1_314_novelty_vs_qc_spatial_maps.png)  
**Figure S1a (Challenge 3.14 Spatial Maps).** Seed-0 spatial behavior at `10%` probe budget on official Challenge `3.14` SPM (`artificial_defect_cAFM`, top) and Cryo-STEM EELS (`cryo_sei_id1385`, bottom). `Naive Outlier Chaser` chases transient glitches and read-noise spikes, whereas `PACE-SEI 3-Gate` rejects artifacts online (red) and targets true physical defect/SEI boundaries (green).

![Challenge 3.14 Scale-Invariant Gate 1 and Gate 3 Diagnostics](figures/fig3_314_cross_modality_generalization.png)  
**Figure S1b (Challenge 3.14 Scale-Invariant Physics Plane).** **(a)** Dimensionless Gate 1 high-frequency residual variance ($f_{\text{hf}} \ge 0.85$) and top-6 channel spike score ($\ge 0.45$) isolate broadband read-noise bursts (`95.1%` rejected) and impulse/cosmic-ray spikes (`69.6%` rejected) without modality-specific retraining. **(b)** Gate 3 fast-scan neighbor coherence raises rejection of smooth single-pixel transients from `0.5%` (single-spectrum QC) to `74.7%`.

![Challenge 3.14 Real Recorded Spectra and Artifact Signatures](figures/fig4_314_real_spectra_and_artifacts.png)  
**Figure S1c (Real Multi-Instrument Spectra — Challenge 3.14).** Recorded signatures across official `3.14` SPM presets (`PTO_BEPS_1d3um`, `artificial_defect_cAFM`) and `cryo_sei_id1385` EELS (`C`/`N`/`O`/`F` K-edges), showing the clean separation of true physical novelty from transient drifts, read-noise bursts, and impulse spikes.

---

## S2. Side-Quest Transfer (`Challenge 1.27`: *Trust the Fill*, UTK) & Earlier Pillar 2 Foundation (Connor Vernachio)

Beyond the primary Challenge `3.14` pipeline, PR `#2` (**Connor Vernachio**, University of Tennessee, Knoxville) contributes both a self-contained optional transfer suite for **Miro Challenge `1.27` (*Trust the Fill*)** and the foundational non-raster digital-twin / replay infrastructure underlying Pillar 2:

![Connor Vernachio Challenge 1.27 GP Fill and Pillar 2 EDMORE Scans](figures/figS3_connor_gp_inpainting_and_edmore.png)  
**Figure S2 (Challenge 1.27 Side Quest & Earlier Pillar 2 Foundation).**  
- **(a) Challenge `1.27` GP Inpainting & Predictive Uncertainty (`src/adaptive_dose/trust_the_fill.py`, `sparse_fill.py`, `fill_vs_tps.py`, `compare_tables.py`):** Per-pixel GP prediction with uncertainty calibration (`matern`, tapered `empirical` autocovariance, and `auto` marginal-likelihood selection). On 34%-masked `id964` C K-edge maps, `trust_the_fill` achieves `15.1%` RMSE, `0.48` SSIM, and calibrated `77%` `±1σ` / `94%` `±2σ` coverage. On equal-dose `5%` `id945` scans (`fill_vs_tps.py`), low-dwell raster + `PCA8` (`3.5%` L2 / `14.2%` C-K) remains stronger than sparse+GP (`7.1%` / `17.8%`) and Moha's `TPS` (`6.3%` / `16.3%`) under global dose limits.  
- **(b) Earlier Pillar 2 Digital-Twin & Replay Work (`plugins/edmore/`, `src/dm4_reader.py`, `src/adaptive_dose/replay.py`, `steer.py`, `multipass.py`):** Calibrated `EDMORE` `sem_twin`/`tem_twin` external scan plugins (`±8 V` SmartSEM NI-DAQ mapping and documented beam-parking quirks in `plugins/edmore/SKILL.md`), pure-Python HyperSpy-free `.dm4` ingestion (`24×32×2048`), binomial half-split electron-conserving replay (`POOL = 0.5`), and PCA-gradient multi-pass steering (`0.899` mean organic survival, `0.1825 Dc` peak).

---

## S3. Companion Challenge 3.14 Stress-Test Study (Mohamed Othman Ayari)

Audited companion scripts and fail-closed `WindowQC` / persistent-artifact benchmarks (`720 + 450` arm-runs) ship cleanly under [`challenges/challenge_314_release/`](../challenges/challenge_314_release/) and [`challenges/challenge_314_window_addendum/`](../challenges/challenge_314_window_addendum/). See [`challenges/README.md`](../challenges/README.md).
