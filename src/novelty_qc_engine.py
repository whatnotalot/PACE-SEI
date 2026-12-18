"""Three-gate active novelty discovery vs. quality-control engine for Challenge 3.14.

Unifies scale-invariant single-spectrum physics (``f_hf`` read-noise collapse & impulse
spike detection), ``CumulativeDoseGuard`` fluence capping, and active 1-neighbor spatial
coherence verification so real physical novelty (domains, defects, cryo-SEI phase edges)
is separated from detector/transient artifacts under strict probe budgets.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from mexpsimu_adapter import CorruptedMicroscope, ProbeObservation


@dataclass
class OutlierFeatures:
    """Physics features extracted strictly from observed spectra (no hidden labels)."""

    z_outlier: float
    f_hf: float
    spike_score: float
    cos_neighbor: float
    z_neighbor: float
    gate1_qc_reject: bool
    pred_label: str  # "normal" | "novelty" | "artifact"


class OnlineSubspaceModel:
    """Incremental scale-invariant SVD residual + PC Mahalanobis outlier detector."""

    def __init__(self, rank: int = 5) -> None:
        self.rank = int(rank)
        self.mean: np.ndarray | None = None
        self.ch_scale: np.ndarray | None = None
        self.vt: np.ndarray | None = None
        self.pc_var: np.ndarray | None = None
        self.res_std: np.ndarray | None = None
        self.score_med: float = 0.0
        self.score_mad: float = 1.0

    def fit(self, spectra_list: list[np.ndarray]) -> None:
        x = np.asarray(spectra_list, dtype=np.float64)
        self.mean = np.mean(x, axis=0)
        sd = np.std(x, axis=0)
        floor = max(float(np.median(sd)) * 0.25, 1e-12)
        self.ch_scale = np.maximum(sd, floor)

        z = (x - self.mean) / self.ch_scale
        k = min(self.rank, max(1, min(z.shape) - 1))
        u, s, vt = np.linalg.svd(z, full_matrices=False)
        self.vt = vt[:k]
        proj = z @ self.vt.T
        self.pc_var = np.maximum(np.var(proj, axis=0), 1e-6)
        rec = proj @ self.vt
        res = z - rec
        self.res_std = np.maximum(np.std(res, axis=0), 0.15)

        scores = self._raw_scores(x)
        med = float(np.median(scores))
        mad = float(1.4826 * np.median(np.abs(scores - med)))
        self.score_med = med
        self.score_mad = max(mad, 0.15 * max(med, 1e-6), 1e-6)

    def _raw_scores(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mean) / self.ch_scale
        proj = z @ self.vt.T
        res = z - proj @ self.vt
        res_term = np.sqrt(np.mean(res ** 2, axis=1))
        mahal_term = np.sqrt(np.mean((proj ** 2) / self.pc_var, axis=1))
        return res_term + 0.35 * mahal_term

    def residual_vector(self, spectrum: np.ndarray) -> np.ndarray:
        z = (np.asarray(spectrum, dtype=np.float64) - self.mean) / self.ch_scale
        proj = z @ self.vt.T
        res = z - proj @ self.vt
        return res / self.res_std

    def outlier_z(self, spectrum: np.ndarray) -> float:
        raw = float(self._raw_scores(np.asarray(spectrum, dtype=np.float64)[None, :])[0])
        return (raw - self.score_med) / self.score_mad


def single_spectrum_qc_metrics(
    residual: np.ndarray,
    f_hf_thresh: float = 0.85,
    spike_thresh: float = 0.45,
) -> tuple[float, float, bool]:
    """Compute Gate 1 high-frequency read-noise fraction and impulse-spike energy concentration.

    - ``f_hf = Var(diff(r)) / (2 * Var(r))``: ~1.0 for uncorrelated white read-noise bursts,
      smaller for spectrally smooth physical changes (domains, defects, EELS edges).
    - ``spike_score``: fraction of total residual L2 energy concentrated in the top-6 high-pass
      channels ``|r - med5(r)|``: >0.45 for localized cosmic-ray/glitch spikes, <0.15 for
      smooth transitions and distributed Gaussian noise.

    Returns ``(f_hf, spike_score, is_qc_artifact)``.
    """
    r = np.asarray(residual, dtype=np.float64)
    # 1. Dimensionless high-frequency noise variance fraction: Var(diff(r))/(2*Var(r))
    diff_var = 0.5 * float(np.var(np.diff(r)))
    tot_var = float(np.var(r)) + 1e-12
    f_hf = float(np.clip(diff_var / tot_var, 0.0, 1.5))

    # 2. Impulsive spike energy concentration vs. 5-channel median baseline
    med5 = median_filter(r, size=5, mode="nearest")
    hp2 = (r - med5) ** 2
    k_top = min(6, len(hp2))
    spike_score = float(np.sum(np.partition(hp2, -k_top)[-k_top:]) / (np.sum(r ** 2) + 1e-12))

    is_spike = spike_score >= spike_thresh
    is_noise = f_hf >= f_hf_thresh
    return f_hf, spike_score, bool(is_noise or is_spike)


def _blue_noise_order(ny: int, nx: int, seed: int) -> list[tuple[int, int]]:
    """Deterministic greedy Mitchell-style blue-noise pixel schedule."""
    yy, xx = np.indices((ny, nx))
    xy = np.column_stack((xx.ravel(), yy.ravel())).astype(np.float64)
    npix = ny * nx
    corners = [0, nx - 1, (ny - 1) * nx, npix - 1]
    chosen = list(dict.fromkeys(corners))
    in_chosen = np.zeros(npix, dtype=bool)
    in_chosen[chosen] = True
    pool = [i for i in range(npix) if not in_chosen[i]]

    rng = np.random.default_rng(int(seed) + 77)
    dist = np.min(np.sum((xy[:, None] - xy[chosen][None, :]) ** 2, axis=2), axis=1)
    while pool:
        m = min(32, len(pool))
        cand_pos = rng.choice(len(pool), size=m, replace=False)
        best_pos = int(cand_pos[np.argmax(dist[[pool[j] for j in cand_pos]])])
        idx = pool.pop(best_pos)
        chosen.append(idx)
        dist = np.minimum(dist, np.sum((xy - xy[idx]) ** 2, axis=1))
    return [(i // nx, i % nx) for i in chosen]


def _neighbors4(r: int, c: int, ny: int, nx: int) -> list[tuple[int, int]]:
    out = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < ny and 0 <= nc < nx:
            out.append((nr, nc))
    return out


def _neighbors8(r: int, c: int, ny: int, nx: int) -> list[tuple[int, int]]:
    out = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = r + dr, c + dc
            if 0 <= nr < ny and 0 <= nc < nx:
                out.append((nr, nc))
    return out


def run_active_policy(
    env: CorruptedMicroscope,
    policy: str,
    budget_frac: float = 0.10,
    seed: int = 0,
    z_thresh: float = 3.2,
    f_hf_thresh: float = 0.85,
    spike_thresh: float = 0.45,
    coherence_thresh: float = 0.45,
    refine_burst: int = 4,
) -> dict:
    """Execute one active policy on ``CorruptedMicroscope`` and return metrics & traces."""
    valid_policies = ("uniform_random", "naive_chaser", "single_spectrum_qc", "pace_sei_3gate")
    if policy not in valid_policies:
        raise ValueError(f"Unknown policy {policy!r}; expected one of {valid_policies}")

    ny, nx, npix = env.ny, env.nx, env.npix
    budget_probes = max(25, int(round(float(budget_frac) * npix)))
    warmup_n = max(18, min(int(round(0.20 * budget_probes)), npix // 4))

    visited = np.zeros((ny, nx), dtype=bool)
    pred_map = np.full((ny, nx), "unvisited", dtype=object)
    rng = np.random.default_rng(int(seed) + 505)

    # Phase 1: Warm-up initial subspace fit
    if policy == "uniform_random":
        order = [(i // nx, i % nx) for i in rng.permutation(npix)]
    else:
        order = _blue_noise_order(ny, nx, seed=seed)

    warmup_obs: list[ProbeObservation] = []
    for r, c in order:
        if len(warmup_obs) >= warmup_n or env.visit_count >= budget_probes:
            break
        if visited[r, c] or not env.can_probe_safely(r, c):
            continue
        obs = env.probe(r, c)
        visited[r, c] = True
        pred_map[r, c] = "normal"
        warmup_obs.append(obs)

    # Robust trimmed fit (exclude top 15% highest-norm deviations during subspace init)
    raw_mat = np.asarray([o.spectrum for o in warmup_obs], dtype=np.float64)
    med0 = np.median(raw_mat, axis=0)
    sd0 = np.maximum(np.std(raw_mat, axis=0), 1e-12)
    init_dev = np.sqrt(np.mean(((raw_mat - med0) / sd0) ** 2, axis=1))
    keep_n = max(8, int(round(0.85 * len(warmup_obs))))
    keep_idx = np.argsort(init_dev)[:keep_n]
    normal_buffer = [warmup_obs[i].spectrum for i in keep_idx]

    subspace = OnlineSubspaceModel(rank=5)
    subspace.fit(normal_buffer)

    explore_cursor = 0
    refine_queue: list[tuple[int, int]] = []
    outlier_records: list[dict] = []
    flagged_outliers = 0
    true_positives_novelty = 0
    false_positives_novelty = 0
    artifacts_encountered = sum(1 for o in warmup_obs if o.is_artifact)
    artifacts_rejected = 0
    outlier_artifacts_total = 0
    outlier_artifacts_rejected = 0
    wasted_refine_probes = 0
    refinement_origin_is_artifact: dict[tuple[int, int], bool] = {}

    def next_explore() -> tuple[int, int] | None:
        nonlocal explore_cursor
        while explore_cursor < len(order):
            rr, cc = order[explore_cursor]
            explore_cursor += 1
            if not visited[rr, cc] and env.can_probe_safely(rr, cc):
                return rr, cc
        return None

    # Record warm-up outliers quietly for consistent evaluation? Keep warm-up strictly normal baseline;
    # evaluate active decisions on every post-warmup exploration + triggered refinement probes.
    while env.visit_count < budget_probes:
        from_refine = False
        target = None
        while refine_queue:
            cand = refine_queue.pop(0)
            if not visited[cand] and env.can_probe_safely(*cand):
                target = cand
                from_refine = True
                break
        if target is None:
            target = next_explore()
        if target is None:
            break

        r, c = target
        obs = env.probe(r, c)
        visited[r, c] = True
        if from_refine and refinement_origin_is_artifact.get((r, c), False):
            wasted_refine_probes += 1
        if obs.is_artifact:
            artifacts_encountered += 1

        z_out = subspace.outlier_z(obs.spectrum)
        if policy == "uniform_random":
            # Statistical thresholding only without refinement bursts
            if z_out >= z_thresh:
                pred_map[r, c] = "novelty"
                flagged_outliers += 1
                if obs.is_novelty:
                    true_positives_novelty += 1
                else:
                    false_positives_novelty += 1
                    if obs.is_artifact:
                        pass
            else:
                pred_map[r, c] = "normal"
            continue

        if z_out < z_thresh:
            pred_map[r, c] = "normal"
            if len(normal_buffer) < 120:
                normal_buffer.append(obs.spectrum)
                if len(normal_buffer) % 20 == 0:
                    subspace.fit(normal_buffer)
            continue

        # Spectrum is an outlier (z_out >= z_thresh)
        flagged_outliers += 1
        if obs.is_artifact:
            outlier_artifacts_total += 1
        res = subspace.residual_vector(obs.spectrum)
        f_hf, sp_score, gate1_reject = single_spectrum_qc_metrics(
            res, f_hf_thresh=f_hf_thresh, spike_thresh=spike_thresh
        )

        cos_nb = 0.0
        z_nb = 0.0
        pred_is_novelty = True
        verified_pairs: list[tuple[ProbeObservation, tuple[int, int], float]] = []

        if policy == "naive_chaser":
            pred_is_novelty = True
        elif policy == "single_spectrum_qc":
            pred_is_novelty = not gate1_reject
        elif policy == "pace_sei_3gate":
            if gate1_reject:
                pred_is_novelty = False
            elif from_refine:
                # Already adjacent to a confirmed coherent anomaly -> skip redundant neighbor check
                pred_is_novelty = True
                cos_nb = 1.0
                z_nb = z_out
            else:
                # Gate 3: Pick unvisited neighbors closest in free survey contrast (stays inside phase/domain)
                cands = [
                    (nr, nc)
                    for nr, nc in _neighbors8(r, c, ny, nx)
                    if not visited[nr, nc] and env.can_probe_safely(nr, nc)
                ]
                cands.sort(key=lambda rc: abs(float(env.survey_image[rc[0], rc[1]] - env.survey_image[r, c])))
                if not cands or env.visit_count >= budget_probes:
                    pred_is_novelty = not gate1_reject
                else:
                    r_sm = uniform_filter1d(res, size=7, mode="nearest")
                    r_sm_norm = float(np.linalg.norm(r_sm))
                    max_checks = 2 if z_out >= 1.5 * z_thresh else 1
                    pred_is_novelty = False
                    for nb_cand in cands[:max_checks]:
                        if env.visit_count >= budget_probes:
                            break
                        nb_obs = env.probe(*nb_cand)
                        visited[nb_cand] = True
                        if nb_obs.is_artifact:
                            artifacts_encountered += 1
                        res_nb = subspace.residual_vector(nb_obs.spectrum)
                        z_cand = subspace.outlier_z(nb_obs.spectrum)
                        _, _, nb_g1_rej = single_spectrum_qc_metrics(
                            res_nb, f_hf_thresh=f_hf_thresh, spike_thresh=spike_thresh
                        )
                        nb_sm = uniform_filter1d(res_nb, size=7, mode="nearest")
                        denom = max(r_sm_norm * float(np.linalg.norm(nb_sm)), 1e-12)
                        cos_cand = float(np.dot(r_sm, nb_sm) / denom)
                        verified_pairs.append((nb_obs, nb_cand, z_cand))
                        cos_nb = max(cos_nb, cos_cand)
                        z_nb = max(z_nb, z_cand)
                        if (not nb_g1_rej) and (
                            (cos_cand >= coherence_thresh and z_cand >= 0.50 * z_thresh)
                            or (z_cand >= 0.85 * z_thresh and cos_cand >= 0.15)
                        ):
                            pred_is_novelty = True
                            break
                        # If the 1st neighbor itself failed Gate 1 (artifact), don't waste a 2nd probe unless ambiguous normal
                        if nb_g1_rej:
                            break

        pred_label = "novelty" if pred_is_novelty else "artifact"
        pred_map[r, c] = pred_label
        if obs.is_artifact and not pred_is_novelty:
            artifacts_rejected += 1
            outlier_artifacts_rejected += 1
        if pred_is_novelty:
            if obs.is_novelty:
                true_positives_novelty += 1
            else:
                false_positives_novelty += 1
        outlier_records.append(
            {
                "row": r,
                "col": c,
                "z_out": round(float(z_out), 4),
                "f_hf": round(float(f_hf), 4),
                "spike_score": round(float(sp_score), 4),
                "cos_neighbor": round(float(cos_nb), 4),
                "z_neighbor": round(float(z_nb), 4),
                "true_label": obs.true_label,
                "pred_label": pred_label,
            }
        )

        # If Gate 3 probed neighbor(s), classify each appropriately too
        for nb_obs, (nr, nc), z_cand in verified_pairs:
            if z_cand >= z_thresh:
                if nb_obs.is_artifact:
                    outlier_artifacts_total += 1
                _, _, nb_g1_rej = single_spectrum_qc_metrics(
                    subspace.residual_vector(nb_obs.spectrum),
                    f_hf_thresh=f_hf_thresh,
                    spike_thresh=spike_thresh,
                )
                nb_pred = "novelty" if (pred_is_novelty and not nb_g1_rej) else "artifact"
                pred_map[nr, nc] = nb_pred
                if nb_obs.is_artifact and nb_pred == "artifact":
                    artifacts_rejected += 1
                    outlier_artifacts_rejected += 1
                if nb_pred == "novelty":
                    if nb_obs.is_novelty:
                        true_positives_novelty += 1
                    else:
                        false_positives_novelty += 1
            else:
                pred_map[nr, nc] = "normal"

        # Enqueue local refinement only when classified as physical novelty (and not inside an existing burst)
        if pred_is_novelty and (not from_refine):
            added = 0
            for nr, nc in _neighbors4(r, c, ny, nx) + _neighbors8(r, c, ny, nx):
                if added >= refine_burst:
                    break
                if not visited[nr, nc] and (nr, nc) not in refine_queue and env.can_probe_safely(nr, nc):
                    refine_queue.append((nr, nc))
                    refinement_origin_is_artifact[(nr, nc)] = not obs.is_novelty
                    added += 1

    # Compute exact Challenge 3.14 quantitative metrics
    total_novelty_gt = int(env.novelty_mask.sum())
    discovered_novelty_gt = int(np.sum((pred_map == "novelty") & env.novelty_mask))

    prec = (
        true_positives_novelty / max(true_positives_novelty + false_positives_novelty, 1)
    )
    # Encountered novelty recall & total map discovery recall
    encountered_novelty = int(np.sum(visited & env.novelty_mask))
    rec_encountered = true_positives_novelty / max(encountered_novelty, 1)
    f1_outlier = (
        2.0 * prec * rec_encountered / max(prec + rec_encountered, 1e-12)
        if (prec + rec_encountered) > 0
        else 0.0
    )
    discovery_recall_total = discovered_novelty_gt / max(total_novelty_gt, 1)
    artifact_reject_rate = artifacts_rejected / max(artifacts_encountered, 1)
    outlier_artifact_reject_rate = outlier_artifacts_rejected / max(outlier_artifacts_total, 1)
    wasted_probe_pct = 100.0 * wasted_refine_probes / max(env.visit_count, 1)

    upper_e_a2 = env.max_guard_upper_e_a2()
    max_v = env.max_visits_per_pixel()
    guard_ok = (
        bool(upper_e_a2 <= env.guard.limit_e_a2 + 1e-8)
        if env.enforce_dose_guard and upper_e_a2 is not None
        else bool(max_v <= 1)
    )

    return {
        "metrics": {
            "dataset": env.dataset_name,
            "policy": policy,
            "seed": int(seed),
            "grid_shape": f"{ny}x{nx}",
            "visits": int(env.visit_count),
            "budget_probes": int(budget_probes),
            "total_novelty_gt": total_novelty_gt,
            "discovered_novelty": discovered_novelty_gt,
            "discovery_recall_pct": round(100.0 * discovery_recall_total, 2),
            "novelty_precision_pct": round(100.0 * prec, 2),
            "novelty_encounter_recall_pct": round(100.0 * rec_encountered, 2),
            "novelty_f1": round(float(f1_outlier), 4),
            "artifacts_encountered": int(artifacts_encountered),
            "artifacts_rejected": int(artifacts_rejected),
            "artifact_rejection_pct": round(100.0 * artifact_reject_rate, 2),
            "outlier_artifacts_total": int(outlier_artifacts_total),
            "outlier_artifacts_rejected": int(outlier_artifacts_rejected),
            "outlier_artifact_rejection_pct": round(100.0 * outlier_artifact_reject_rate, 2),
            "wasted_refine_probes": int(wasted_refine_probes),
            "wasted_probe_pct": round(wasted_probe_pct, 2),
            "safety_cap_type": "electron_fluence_guard_0.5Dc" if env.enforce_dose_guard else "spm_single_visit_cap",
            "max_visits_per_pixel": max_v,
            "max_guard_upper_e_a2": round(upper_e_a2, 4) if upper_e_a2 is not None else None,
            "guard_limit_e_a2": round(float(env.guard.limit_e_a2), 4) if env.enforce_dose_guard else None,
            "guard_compliant": guard_ok,
        },
        "pred_map": pred_map,
        "visited": visited,
        "outlier_records": outlier_records,
    }
