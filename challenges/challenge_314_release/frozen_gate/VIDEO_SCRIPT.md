# Suggested ~2-minute challenge 3.14 segment (team review draft)

In autonomous microscopy, the most unusual spectrum is not always the most scientifically valuable. Noise, instrument artifacts and genuine changes in the material can all create outliers. PACE-SEI extends our active spectroscopy framework with a quality-aware acquisition and confirmation policy.

We first learn the normal spectral subspace from separate reference measurements. The scout stage scores spectral residuals while penalizing rough, noise-like features. Rather than repeat every measurement, we allocate 48 targeted repeats among 128 scout positions. We compare their broad residuals for consistency and flag persistent candidates.

Our recorded-background validation covers four mexpsimu datasets and five EELS datasets from the merged PACE-SEI framework. Across 2,925 strategy evaluations with controlled synthetic perturbations, the original quality-aware approach ranks first among five tested methods in the narrow-artifact scenario on every dataset. Its pooled F1 is 0.407 on mexpsimu and 0.730 on EELS, compared with 0.131 and 0.258 for raw novelty. All methods have the same scout and repeat budget, with reference and calibration overhead reported separately.

The harder experiment also exposes a fundamental problem: a persistent artifact can produce exactly the same spectrum as genuine novelty. Our new gate requests independent corroboration and otherwise abstains. Under an idealized simulated control that selectively removes the artifact, it rejects all 60 artifact acceptances of the equal-budget repeat-only baseline, while retaining 70 true injection detections in aggregate. Recall remains low; this is a proof of concept, not physical ground truth.

Our goal is trustworthy active discovery: prioritize informative measurements, preserve uncertainty, and never confuse repeatability with a proven physical phenomenon. The code and evidence include both favorable and unfavorable experiments so the scientific claims remain reproducible and bounded.
