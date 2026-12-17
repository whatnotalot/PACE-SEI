# Challenge 3.14 | suggested two-minute narration (team review)

An unusual spectrum is not necessarily a discovery. In autonomous microscopy, genuine material changes, detector noise and persistent artifacts can all create outliers. Our PACE-SEI extension uses quality-aware active acquisition to identify repeatable spectral candidates and requests independent evidence when their physical origin is uncertain.

We learn a reference spectral subspace and score broad residuals while penalizing rough, noise-like features. Rather than repeat every point, we allocate 48 targeted repeats among 128 scout locations. This provides a matched-budget comparison against raw novelty ranking and random confirmation, with reference and calibration costs reported separately.

Across 2,925 strategy evaluations using four mexpsimu and five PACE-SEI EELS recorded backgrounds with artificial perturbations, our original QC-active method ranked first among five tested methods on each dataset in the narrow-artifact case. Pooled F1 reached 0.407 on mexpsimu and 0.730 on EELS, compared with 0.131 and 0.258 for raw novelty. These are injection-recovery scores, not physical ground-truth classifications.

Persistent broad artifacts expose a fundamental identifiability problem. We therefore tested a conditional corroboration gate. In 1,080 additional strategy evaluations, an idealized selective control reduced accepted injected artifacts from 156 to one in the selective scenario, with 143 true injection detections in aggregate for either arm. This control was simulated; it is not a capability demonstrated on a real microscope. Recall remains low, and invalid controls cause abstention.

Finally, the native mexpsimu demonstration completed 496 reads without injected labels. It flagged one unresolved candidate for independent corroboration and asserted no physical discoveries. Our contribution is a transparent, reproducible path from candidate discovery to quality-controlled scientific decisions, with negative results and limitations preserved alongside favorable evidence.
