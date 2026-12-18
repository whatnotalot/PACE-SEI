"""Cross-modality adapter wrapping mexpsimu (BEPS/cAFM) and STEM-Bank-26 cryo-SEI .dm4 cubes.

Provides:
1. ``export_dm4_as_mexpsimu_preset``: Converts archival cryo-SEI ``.dm4`` EELS cubes into
   standard ``mexpsimu`` ``.npz`` presets (``image``, ``spectra``, ``vstep``).
2. ``compute_ground_truth_novelty_mask``: Extracts spatially coherent spectral anomalies
   (domains, defects, SEI boundaries) free of isolated 1-pixel detector noise.
3. ``CorruptedMicroscope``: Wraps ``mexpsimu.Microscope`` with reproducible Seed-controlled
   QC artifacts (impulsive spikes, broadband read-noise bursts, and smooth single-pixel
   transient drifts) plus optional ``CumulativeDoseGuard`` fluence accounting.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mexpsimu
import numpy as np
from scipy import ndimage

from cumulative_dose_guard import CumulativeDoseGuard
import scan_coupling
import sei_physics


def export_dm4_as_mexpsimu_preset(
    cube_id: str,
    out_dir: Path,
    energy_bin: int = 4,
) -> Path:
    """Convert a STEM-Bank-26 .dm4 EELS cube into a mexpsimu-compatible .npz preset."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"cryo_sei_id{cube_id}.npz"
    if out_path.exists():
        return out_path

    d = scan_coupling.load_cube(cube_id)
    # Denoise lightly only for clean underlying signal extraction? Wait: preserve real raw EELS electrons!
    cube_e = np.maximum(d["cube"], 0.0) / float(d["gain"])
    ny, nx, nch = cube_e.shape
    n_trim = (nch // energy_bin) * energy_bin
    spectra = cube_e[:, :, :n_trim].reshape(ny, nx, n_trim // energy_bin, energy_bin).sum(axis=-1)
    vstep = d["energy"][:n_trim].reshape(n_trim // energy_bin, energy_bin).mean(axis=-1)
    image = spectra.sum(axis=-1)

    np.savez(
        out_path,
        image=image.astype(np.float32),
        spectra=spectra.astype(np.float32),
        vstep=vstep.astype(np.float64),
    )
    return out_path


def compute_ground_truth_novelty_mask(
    spectra: np.ndarray,
    top_frac: float = 0.06,
    rank: int = 4,
) -> np.ndarray:
    """Extract contiguous physical novelty regions from a full (ny, nx, nch) cube."""
    ny, nx, nch = spectra.shape
    flat = np.asarray(spectra, dtype=np.float64).reshape(ny * nx, nch)
    med = np.median(flat, axis=0)
    scale = np.std(flat, axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    z = (flat - med) / scale

    k = min(rank, max(1, min(z.shape) - 1))
    _, _, vt = np.linalg.svd(z, full_matrices=False)
    proj = z @ vt[:k].T
    rec = proj @ vt[:k]
    resid_norm2 = np.mean((z - rec) ** 2, axis=1)

    pc_var = np.maximum(np.var(proj, axis=0), 1e-9)
    mahal2 = np.mean((proj ** 2) / pc_var, axis=1)
    raw_score = (resid_norm2 + 0.35 * mahal2).reshape(ny, nx)

    # Spatial Gaussian smoothing suppresses isolated single-pixel readout noise in ground truth
    smooth_score = ndimage.gaussian_filter(raw_score, sigma=1.0, mode="reflect")
    thresh = np.percentile(smooth_score, 100.0 * (1.0 - top_frac))
    mask = smooth_score >= thresh

    # Remove isolated 1-pixel islands so every novelty region is physically coherent (>=2 px)
    labeled, n_comp = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    if n_comp > 0:
        counts = np.bincount(labeled.ravel())
        keep = counts >= 2
        keep[0] = False
        mask = keep[labeled]
    return mask.astype(bool)


@dataclass(frozen=True)
class ProbeObservation:
    """Single probe readout with hidden evaluation ground truth label."""

    row: int
    col: int
    spectrum: np.ndarray
    true_label: str  # "normal" | "novelty" | "artifact_spike" | "artifact_read_noise" | "artifact_transient"
    is_artifact: bool
    is_novelty: bool


class CorruptedMicroscope:
    """Deterministic active-experiment environment wrapping mexpsimu.Microscope."""

    def __init__(
        self,
        dataset_name: str,
        data_dir: Path | None = None,
        seed: int = 0,
        spike_rate: float = 0.035,
        noise_rate: float = 0.035,
        transient_rate: float = 0.035,
        enforce_dose_guard: bool = False,
        dwell_frac_per_visit: float = 0.15,
    ) -> None:
        self.dataset_name = dataset_name
        if data_dir is not None and (Path(data_dir) / f"{dataset_name}.npz").exists():
            self.scope = mexpsimu.Microscope(Path(data_dir) / f"{dataset_name}.npz")
        else:
            self.scope = mexpsimu.Microscope(dataset_name)

        self.ny, self.nx = self.scope.dataset.measurement_shape
        self.npix = self.ny * self.nx
        self.vstep = self.scope.dataset.recorded_voltage
        if self.vstep is None:
            _, _ = self.scope.spectroscopy(0, 0, units="px")
            # Fallback monotonic axis matching spectrum length
            nch = int(self.scope.dataset.spectra.shape[-1])
            self.vstep = np.arange(nch, dtype=np.float64)
        self.raw_spectra = np.asarray(self.scope.dataset.spectra, dtype=np.float64)
        self.nch = int(self.raw_spectra.shape[-1])
        self.survey_channel = self.scope.list_channels()[0]
        self.survey_image = np.asarray(self.scope.scan_image(self.survey_channel), dtype=np.float64)

        self.novelty_mask = compute_ground_truth_novelty_mask(self.raw_spectra, top_frac=0.06)

        # Estimate clean baseline residual scale across dataset channels (scale-invariant)
        flat = self.raw_spectra.reshape(self.npix, self.nch)
        diffs = np.diff(flat, axis=1)
        self.baseline_hf_rms = max(float(np.median(np.std(diffs, axis=1)) / np.sqrt(2.0)), 1e-12)
        self.baseline_spec_std = max(float(np.median(np.std(flat, axis=1))), 1e-12)
        self.spec_amp = max(self.baseline_spec_std, self.baseline_hf_rms * 4.0)

        # Assign deterministic per-pixel artifact types strictly outside novelty regions
        self.rng = np.random.default_rng(int(seed))
        self.artifact_map = np.full((self.ny, self.nx), "normal", dtype=object)
        non_nov = np.argwhere(~self.novelty_mask)
        perm = self.rng.permutation(len(non_nov))
        n_spike = int(round(spike_rate * self.npix))
        n_noise = int(round(noise_rate * self.npix))
        n_trans = int(round(transient_rate * self.npix))
        idx_cursor = 0
        for count, tag in [
            (n_spike, "artifact_spike"),
            (n_noise, "artifact_read_noise"),
            (n_trans, "artifact_transient"),
        ]:
            chosen = non_nov[perm[idx_cursor : idx_cursor + count]]
            for r, c in chosen:
                self.artifact_map[r, c] = tag
            idx_cursor += count

        self.artifact_map[self.novelty_mask] = "novelty"

        # Smooth spectral template for realistic tip-slip / transient charging / beam shift
        t = np.linspace(0.0, 1.0, self.nch)
        self.transient_basis = np.column_stack([
            t - 0.5,
            np.sin(2.0 * np.pi * t),
            np.exp(-((t - 0.35) ** 2) / (2.0 * 0.08 ** 2)),
        ])

        # Model-only dose-safety bookkeeping
        self.enforce_dose_guard = bool(enforce_dose_guard)
        self.dwell_frac_per_visit = float(dwell_frac_per_visit)
        dc_org = sei_physics.critical_dose_by_phase(kv=200.0, temp_k=96.3)["organic"]
        self.guard = CumulativeDoseGuard(
            ny=self.ny,
            nx=self.nx,
            full_dwell_dose=40.0,
            dc_limiting=dc_org,
            cap_dc=0.5,
        )
        self.fraction_map = np.zeros((self.ny, self.nx), dtype=np.float64)
        self.visit_counts = np.zeros((self.ny, self.nx), dtype=np.int32)
        self.visit_count = 0

    def can_probe_safely(self, row: int, col: int) -> bool:
        """Check Gate 2 safety cap: electron fluence guard (STEM) or single-visit cap (SPM)."""
        if not self.enforce_dose_guard:
            return bool(self.visit_counts[row, col] < 1)
        if self.fraction_map[row, col] > 0.0:
            return False
        cand = self.fraction_map.copy()
        cand[row, col] += self.dwell_frac_per_visit
        return self.guard.is_feasible(cand)

    def probe(self, row: int, col: int) -> ProbeObservation:
        """Move mexpsimu tip to (row, col), read spectrum, and apply any QC artifact."""
        r = int(np.clip(row, 0, self.ny - 1))
        c = int(np.clip(col, 0, self.nx - 1))
        self.scope.move_tip(c, r, units="px")
        _, resp = self.scope.spectroscopy()
        spec = np.asarray(resp, dtype=np.float64).copy()

        self.fraction_map[r, c] += self.dwell_frac_per_visit
        self.visit_counts[r, c] += 1
        self.visit_count += 1

        label = str(self.artifact_map[r, c])
        if label == "artifact_spike":
            n_sp = int(self.rng.integers(2, 4))
            locs = self.rng.choice(self.nch, size=n_sp, replace=False)
            signs = self.rng.choice([-1.0, 1.0], size=n_sp)
            # Only positive spikes on strictly non-negative counts/EELS if dataset >= 0
            if np.min(self.raw_spectra) >= 0.0:
                signs = np.ones(n_sp)
            spec[locs] += signs * self.rng.uniform(4.5, 7.5, size=n_sp) * self.spec_amp
        elif label == "artifact_read_noise":
            # Heavy broadband white noise: increases both residual norm and diff variance fraction
            burst_sd = self.rng.uniform(1.6, 2.8) * self.spec_amp
            spec += self.rng.normal(0.0, burst_sd, size=self.nch)
        elif label == "artifact_transient":
            # Smooth coherent-looking drift/charging excursion at a single isolated pixel
            mode_idx = int(self.rng.integers(0, self.transient_basis.shape[1]))
            sign = 1.0 if np.min(self.raw_spectra) >= 0.0 else float(self.rng.choice([-1.0, 1.0]))
            amp = self.rng.uniform(2.8, 4.5) * self.spec_amp
            spec += sign * amp * self.transient_basis[:, mode_idx]

        return ProbeObservation(
            row=r,
            col=c,
            spectrum=spec,
            true_label=label,
            is_artifact=label.startswith("artifact_"),
            is_novelty=(label == "novelty"),
        )

    def max_visits_per_pixel(self) -> int:
        return int(np.max(self.visit_counts))

    def max_guard_upper_e_a2(self) -> float | None:
        if not self.enforce_dose_guard:
            return None
        return float(self.guard.upper_bound_map(self.fraction_map).max())
