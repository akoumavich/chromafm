"""Cohort-first 2D EIC tensor construction (m/z-first MassGrid + nonlinear RT warping)."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import PchipInterpolator

from chromafm.corpus.schema import InjectionRole
from chromafm.extractor._kernels import HAS_NUMBA, materialize_run_track_jit
from chromafm.extractor.io import MS1Run
from chromafm.extractor.metrology import StudyMetrology


@dataclass(slots=True)
class RunMassTrack:
    """Sparse EIC mass track extracted from a single LC-MS run."""

    rep_mz: float
    scan_indices: np.ndarray  # int32, strictly ascending
    intensities: np.ndarray  # float32
    mzs: np.ndarray  # float64
    max_intensity: float


@dataclass
class MassGridRow:
    """One m/z-aligned consensus mass track spanning a cohort of runs."""

    track_id: int
    consensus_mz: float
    run_tracks: dict[int, RunMassTrack] = field(default_factory=dict)  # run_idx -> RunMassTrack

    @property
    def n_runs_present(self) -> int:
        return len(self.run_tracks)

    @property
    def max_intensity(self) -> float:
        return max((t.max_intensity for t in self.run_tracks.values()), default=0.0)


@dataclass
class RTWarp:
    """Monotonic smooth nonlinear RT warping function mapping raw RT -> consensus aligned RT."""

    run_id: str
    knots_raw: np.ndarray
    knots_aligned: np.ndarray
    landmark_raw_rts: np.ndarray
    landmark_ref_rts: np.ndarray
    residual_mad_sec: float
    is_identity: bool = False

    def __post_init__(self) -> None:
        if not self.is_identity and self.knots_raw.size >= 2:
            self._interp = PchipInterpolator(self.knots_raw, self.knots_aligned, extrapolate=False)
            self._left_shift = float(self.knots_aligned[0] - self.knots_raw[0])
            self._right_shift = float(self.knots_aligned[-1] - self.knots_raw[-1])
        else:
            self._interp = None
            self._left_shift = 0.0
            self._right_shift = 0.0

    def raw_to_aligned(self, rt_raw: np.ndarray | float) -> np.ndarray | float:
        """Map raw retention time(s) in seconds to aligned consensus RT."""
        scalar = np.ndim(rt_raw) == 0
        x = np.atleast_1d(np.asarray(rt_raw, dtype=np.float64))
        if self.is_identity or self._interp is None:
            out = x.copy()
        else:
            out = np.empty_like(x)
            left = x < self.knots_raw[0]
            right = x > self.knots_raw[-1]
            mid = ~(left | right)
            if np.any(mid):
                out[mid] = self._interp(x[mid])
            if np.any(left):
                out[left] = x[left] + self._left_shift
            if np.any(right):
                out[right] = x[right] + self._right_shift
        return float(out[0]) if scalar else out


@dataclass
class CohortEICTensor:
    """Aligned 2D EIC tensor X in R^(N_samples x T_aligned) for a single m/z mass track."""

    track_id: int
    consensus_mz: float
    aligned_rt_sec: np.ndarray  # shape: (T,)
    normalized_time_u: np.ndarray  # shape: (T,), dimensionless u = t / FWHM_0
    intensities: np.ndarray  # shape: (N, T), float32/float64
    mz_residuals_ppm: np.ndarray  # shape: (N, T), NaN where intensity == 0


def _merge_same_scan_points(
    scans: np.ndarray,
    mzs: np.ndarray,
    ints: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collapse any duplicate centroids falling in the same scan (sum intensity, weighted m/z)."""
    order = np.argsort(scans, kind="mergesort")
    scans = scans[order]
    mzs = mzs[order]
    ints = ints[order]

    if scans.size <= 1 or np.all(scans[1:] > scans[:-1]):
        return scans.astype(np.int32), mzs.astype(np.float64), ints.astype(np.float32)

    uniq_scans, first_idx = np.unique(scans, return_index=True)
    # Sum intensity and weighted m/z within each unique scan bucket.
    sum_int = np.add.reduceat(ints.astype(np.float64), first_idx)
    sum_w_mz = np.add.reduceat(mzs * ints.astype(np.float64), first_idx)
    avg_mz = sum_w_mz / np.maximum(sum_int, 1e-12)
    return uniq_scans.astype(np.int32), avg_mz.astype(np.float64), sum_int.astype(np.float32)


def _split_wide_cluster(
    scans: np.ndarray,
    mzs: np.ndarray,
    ints: np.ndarray,
    metrology: StudyMetrology,
    n_sigma: float,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Split an overly wide sorted m/z cluster in O(K log K) using searchsorted windowing."""
    # Input `mzs` is already sorted ascending (from extract_run_mass_tracks).
    n = mzs.size
    if n == 0:
        return []
    remaining = np.ones(n, dtype=bool)
    order_int = np.argsort(ints)[::-1]
    subclusters: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    for seed in order_int:
        if not remaining[seed]:
            continue
        seed_mz = float(mzs[seed])
        tol = float(metrology.mz_tolerance_da(seed_mz, n_sigma=n_sigma))
        lo = int(np.searchsorted(mzs, seed_mz - tol, side="left"))
        hi = int(np.searchsorted(mzs, seed_mz + tol, side="right"))
        sub_rem = remaining[lo:hi]
        if not np.any(sub_rem):
            continue
        local_idx = lo + np.flatnonzero(sub_rem)
        remaining[local_idx] = False
        subclusters.append((scans[local_idx], mzs[local_idx], ints[local_idx]))
    return subclusters


def _has_contiguous_chromatographic_run(
    u_scans: np.ndarray,
    u_ints: np.ndarray,
    *,
    min_scans: int,
    min_peak_int: float,
    max_gap: int = 2,
) -> bool:
    """Return True iff sorted scan indices contain >= min_scans contiguous points (gap <= max_gap)
    reaching >= min_peak_int.

    Rejects random non-contiguous detector grass scattered across an entire gradient (e.g. 4 isolated
    noise spikes 5 minutes apart on dense Agilent Q-TOF runs) while preserving every real peak
    (including weak/tailing peaks with occasional 1-scan centroid dropouts).
    """
    n = int(u_scans.size)
    if n < min_scans:
        return False
    breaks = np.flatnonzero(np.diff(u_scans) > max_gap) + 1
    if breaks.size == 0:
        return float(np.max(u_ints)) >= min_peak_int
    start = 0
    for br in breaks:
        b_int = int(br)
        if (b_int - start) >= min_scans and float(np.max(u_ints[start:b_int])) >= min_peak_int:
            return True
        start = b_int
    return (n - start) >= min_scans and float(np.max(u_ints[start:n])) >= min_peak_int


def extract_run_mass_tracks(
    run: MS1Run,
    metrology: StudyMetrology,
    *,
    min_scans: int | None = None,
    n_sigma_within: float = 3.5,
    max_tracks_per_run: int = 20_000,
) -> list[RunMassTrack]:
    """Extract m/z mass tracks from a single run using calibrated self-scaling tolerance."""
    fwhm_scans = metrology.median_fwhm_sec * metrology.scan_rate_hz
    eff_min_scans = (
        min_scans if min_scans is not None else int(np.clip(round(0.65 * fwhm_scans), 3, 6))
    )
    if run.n_centroids == 0 or run.n_scans < eff_min_scans:
        return []

    counts = np.diff(run.scan_offsets)
    scan_ids = np.repeat(np.arange(run.n_scans, dtype=np.int32), counts)

    order = np.argsort(run.mz, kind="mergesort")
    mz_s = run.mz[order]
    int_s = run.intensity[order]
    scan_s = scan_ids[order]

    # Single-linkage break points where consecutive m/z gap exceeds calibrated tolerance.
    tols = np.asarray(metrology.mz_tolerance_da(mz_s[:-1], n_sigma=n_sigma_within), dtype=np.float64)
    breaks = np.flatnonzero(np.diff(mz_s) > tols) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [mz_s.size]))

    # Vectorized pre-filter: drop 1-3 point noise clusters in C before entering Python loop!
    keep_len = (ends - starts) >= eff_min_scans
    starts = starts[keep_len]
    ends = ends[keep_len]
    if starts.size == 0:
        return []

    # Align upstream admission floor with consensus detection threshold to avoid dead noise tracks.
    min_peak_int = max(4.0 * metrology.noise_floor_mad, 1.0)
    tracks: list[RunMassTrack] = []

    for st, en in zip(starts, ends, strict=True):
        c_ints = int_s[st:en]
        if float(np.max(c_ints)) < min_peak_int:
            continue

        c_scans = scan_s[st:en]
        c_mzs = mz_s[st:en]

        med_mz = float(np.median(c_mzs))
        tol_c = float(metrology.mz_tolerance_da(med_mz, n_sigma=n_sigma_within))
        if float(c_mzs[-1] - c_mzs[0]) > 2.5 * tol_c:
            parts = _split_wide_cluster(c_scans, c_mzs, c_ints, metrology, n_sigma=n_sigma_within)
        else:
            parts = [(c_scans, c_mzs, c_ints)]

        for p_scans, p_mzs, p_ints in parts:
            if p_scans.size < eff_min_scans:
                continue
            u_scans, u_mzs, u_ints = _merge_same_scan_points(p_scans, p_mzs, p_ints)
            if u_scans.size < eff_min_scans:
                continue
            max_i = float(np.max(u_ints))
            if max_i < min_peak_int:
                continue
            if not _has_contiguous_chromatographic_run(
                u_scans,
                u_ints,
                min_scans=eff_min_scans,
                min_peak_int=min_peak_int,
                max_gap=2,
            ):
                continue
            w = u_ints.astype(np.float64)
            rep_mz = float(np.sum(u_mzs * w) / np.maximum(np.sum(w), 1e-12))
            tracks.append(
                RunMassTrack(
                    rep_mz=rep_mz,
                    scan_indices=u_scans,
                    intensities=u_ints,
                    mzs=u_mzs,
                    max_intensity=max_i,
                )
            )

    if max_tracks_per_run > 0 and len(tracks) > max_tracks_per_run:
        tracks.sort(key=lambda t: t.max_intensity, reverse=True)
        tracks = tracks[:max_tracks_per_run]
    tracks.sort(key=lambda t: t.rep_mz)
    return tracks


def _merge_two_tracks(a: RunMassTrack, b: RunMassTrack) -> RunMassTrack:
    """Merge two RunMassTracks from the same run into one combined track."""
    scans = np.concatenate([a.scan_indices, b.scan_indices])
    mzs = np.concatenate([a.mzs, b.mzs])
    ints = np.concatenate([a.intensities, b.intensities])
    u_scans, u_mzs, u_ints = _merge_same_scan_points(scans, mzs, ints)
    w = u_ints.astype(np.float64)
    rep_mz = float(np.sum(u_mzs * w) / np.maximum(np.sum(w), 1e-12))
    return RunMassTrack(
        rep_mz=rep_mz,
        scan_indices=u_scans,
        intensities=u_ints,
        mzs=u_mzs,
        max_intensity=float(np.max(u_ints)),
    )


def _extract_run_tracks_worker(
    args: tuple[MS1Run, StudyMetrology, int | None, float],
) -> list[RunMassTrack]:
    run, metrology, min_scans, n_sigma_within = args
    return extract_run_mass_tracks(run, metrology, min_scans=min_scans, n_sigma_within=n_sigma_within)


def build_mass_grid(
    runs: list[MS1Run],
    metrology: StudyMetrology,
    *,
    min_scans: int | None = None,
    n_sigma_within: float = 3.5,
    n_sigma_cohort: float = 4.5,
    max_workers: int = 4,
    max_tracks: int = 15_000,
    precomputed_run_tracks: list[list[RunMassTrack]] | None = None,
) -> list[MassGridRow]:
    """Perform m/z-first cohort alignment across all runs to create the MassGrid."""
    if precomputed_run_tracks is not None:
        if len(precomputed_run_tracks) != len(runs):
            raise ValueError(
                f"precomputed_run_tracks length ({len(precomputed_run_tracks)}) != len(runs) ({len(runs)})"
            )
        per_run_tracks = precomputed_run_tracks
    else:
        total_centroids = sum(r.n_centroids for r in runs)
        if len(runs) > 1 and max_workers > 1 and total_centroids >= 100_000:
            n_w = min(max_workers, len(runs))
            per_run_tracks = [[] for _ in range(len(runs))]
            # Bound in-flight futures to n_w to avoid pickling all runs into IPC memory simultaneously.
            with ProcessPoolExecutor(max_workers=n_w) as pool:
                in_flight: dict[object, int] = {}
                next_idx = 0
                while next_idx < len(runs) or in_flight:
                    while next_idx < len(runs) and len(in_flight) < n_w:
                        fut = pool.submit(
                            _extract_run_tracks_worker,
                            (runs[next_idx], metrology, min_scans, n_sigma_within),
                        )
                        in_flight[fut] = next_idx
                        next_idx += 1
                    done_futs = next(as_completed(list(in_flight.keys())))
                    r_idx = in_flight.pop(done_futs)
                    per_run_tracks[r_idx] = done_futs.result()
        else:
            per_run_tracks = [
                extract_run_mass_tracks(run, metrology, min_scans=min_scans, n_sigma_within=n_sigma_within)
                for run in runs
            ]

    pooled_mz: list[float] = []
    pooled_run: list[int] = []
    pooled_tidx: list[int] = []
    pooled_max: list[float] = []

    for r_idx, tlist in enumerate(per_run_tracks):
        for t_idx, tr in enumerate(tlist):
            pooled_mz.append(tr.rep_mz)
            pooled_run.append(r_idx)
            pooled_tidx.append(t_idx)
            pooled_max.append(tr.max_intensity)

    if not pooled_mz:
        return []

    mz_arr = np.asarray(pooled_mz, dtype=np.float64)
    run_arr = np.asarray(pooled_run, dtype=np.int32)
    tidx_arr = np.asarray(pooled_tidx, dtype=np.int32)
    max_arr = np.asarray(pooled_max, dtype=np.float64)

    order = np.argsort(mz_arr, kind="mergesort")
    mz_arr = mz_arr[order]
    run_arr = run_arr[order]
    tidx_arr = tidx_arr[order]
    max_arr = max_arr[order]

    tols = np.asarray(metrology.mz_tolerance_da(mz_arr[:-1], n_sigma=n_sigma_cohort), dtype=np.float64)
    breaks = np.flatnonzero(np.diff(mz_arr) > tols) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [mz_arr.size]))

    rows: list[MassGridRow] = []
    track_id = 0

    for st, en in zip(starts, ends, strict=True):
        c_mz = mz_arr[st:en]
        c_run = run_arr[st:en]
        c_tidx = tidx_arr[st:en]
        c_max = max_arr[st:en]

        med_mz = float(np.median(c_mz))
        tol_c = float(metrology.mz_tolerance_da(med_mz, n_sigma=n_sigma_cohort))

        # Split wide chained clusters in O(K log K) via binary search around highest-intensity seeds.
        if float(c_mz[-1] - c_mz[0]) > 2.5 * tol_c:
            rem = np.ones(c_mz.size, dtype=bool)
            seed_order = np.argsort(c_max)[::-1]
            groups: list[np.ndarray] = []
            for s_i in seed_order:
                if not rem[s_i]:
                    continue
                s_mz = float(c_mz[s_i])
                s_tol = float(metrology.mz_tolerance_da(s_mz, n_sigma=n_sigma_cohort))
                lo = int(np.searchsorted(c_mz, s_mz - s_tol, side="left"))
                hi = int(np.searchsorted(c_mz, s_mz + s_tol, side="right"))
                sub_rem = rem[lo:hi]
                if not np.any(sub_rem):
                    continue
                members = lo + np.flatnonzero(sub_rem)
                rem[members] = False
                groups.append(members)
        else:
            groups = [np.arange(c_mz.size)]

        rare_xenobiotic_floor = max(25.0 * metrology.noise_floor_mad, 1.0)
        min_runs_present = max(2, int(round(0.02 * len(runs)))) if len(runs) >= 4 else 1
        for grp in groups:
            run_map: dict[int, RunMassTrack] = {}
            w_sum = 0.0
            mz_w_sum = 0.0
            peak_max = 0.0
            for idx in grp:
                r_i = int(c_run[idx])
                tr = per_run_tracks[r_i][int(c_tidx[idx])]
                w = float(tr.max_intensity)
                if w > peak_max:
                    peak_max = w
                w_sum += w
                mz_w_sum += tr.rep_mz * w
                if r_i in run_map:
                    run_map[r_i] = _merge_two_tracks(run_map[r_i], tr)
                else:
                    run_map[r_i] = tr
            # Require cohort-scaled prevalence (2% of runs, min 2) unless peak is a strong rare xenobiotic.
            if len(run_map) < min_runs_present and peak_max < rare_xenobiotic_floor:
                continue
            consensus_mz = mz_w_sum / max(w_sum, 1e-12)
            rows.append(
                MassGridRow(
                    track_id=track_id,
                    consensus_mz=consensus_mz,
                    run_tracks=run_map,
                )
            )
            track_id += 1

    # Guard against pathological million-track noisy files exhausting worker RAM.
    if max_tracks > 0 and len(rows) > max_tracks:
        rows.sort(
            key=lambda r: len(r.run_tracks) * max((t.max_intensity for t in r.run_tracks.values()), default=0.0),
            reverse=True,
        )
        rows = rows[:max_tracks]

    rows.sort(key=lambda r: r.consensus_mz)
    for new_id, row in enumerate(rows):
        row.track_id = new_id
    return rows


def _extract_dominant_apex_rt(
    run: MS1Run,
    track: RunMassTrack,
    metrology: StudyMetrology,
) -> float | None:
    """Return parabolic sub-scan apex RT if track has a single unambiguous dominant peak."""
    if track.scan_indices.size < 4:
        return None
    rts = run.scan_rts_sec[track.scan_indices]
    ints = track.intensities.astype(np.float64)
    rt_span = float(run.scan_rts_sec[-1] - run.scan_rts_sec[0])
    if rt_span <= 0.0:
        return None

    apex_pos = int(np.argmax(ints))
    apex_val = float(ints[apex_pos])
    if apex_val < max(8.0 * metrology.noise_floor_mad, 50.0):
        return None

    # Reject flat solvent/contaminant traces.
    if int(np.sum(ints >= 0.5 * apex_val)) > 0.35 * run.n_scans:
        return None

    apex_rt = float(rts[apex_pos])
    # Reject tracks with a competing secondary peak (> 50% apex height) far away in RT.
    far_mask = np.abs(rts - apex_rt) > max(2.5 * metrology.median_fwhm_sec, 10.0)
    if np.any(far_mask) and float(np.max(ints[far_mask])) > 0.5 * apex_val:
        return None

    # Parabolic 3-point sub-scan refinement when neighbors are consecutive scans.
    if 0 < apex_pos < ints.size - 1:
        y_l, y_c, y_r = ints[apex_pos - 1], ints[apex_pos], ints[apex_pos + 1]
        dt_l = rts[apex_pos] - rts[apex_pos - 1]
        dt_r = rts[apex_pos + 1] - rts[apex_pos]
        dt_max = max(2.5 / max(metrology.scan_rate_hz, 0.1), 1.5)
        if dt_l <= dt_max and dt_r <= dt_max:
            denom = y_l - 2.0 * y_c + y_r
            if denom < -1e-12:
                delta = 0.5 * (y_l - y_r) / denom
                delta = float(np.clip(delta, -0.5, 0.5))
                step = dt_r if delta >= 0 else dt_l
                apex_rt += delta * step
    return apex_rt


def _fit_robust_monotone_warp(
    run_id: str,
    raw_rts: np.ndarray,
    ref_rts: np.ndarray,
    rt_min: float,
    rt_max: float,
    fwhm_sec: float,
    n_knots: int = 18,
) -> RTWarp:
    """Fit a robust Huber-weighted local-linear warp with strict monotonicity via PCHIP."""
    if raw_rts.size < 4 or rt_max <= rt_min:
        return RTWarp(
            run_id=run_id,
            knots_raw=np.array([rt_min, rt_max], dtype=np.float64),
            knots_aligned=np.array([rt_min, rt_max], dtype=np.float64),
            landmark_raw_rts=raw_rts,
            landmark_ref_rts=ref_rts,
            residual_mad_sec=0.0,
            is_identity=True,
        )

    order = np.argsort(raw_rts)
    x = raw_rts[order]
    y = ref_rts[order]
    shifts = y - x

    # Outlier rejection against median shift.
    med_shift = float(np.median(shifts))
    mad_shift = float(1.4826 * np.median(np.abs(shifts - med_shift)))
    thresh = max(4.0 * mad_shift, 3.0 * fwhm_sec, 20.0)
    inliers = np.abs(shifts - med_shift) <= thresh
    if int(np.sum(inliers)) >= 4:
        x = x[inliers]
        y = y[inliers]
        shifts = shifts[inliers]

    span = max(rt_max - rt_min, 1.0)
    knots_x = np.linspace(float(x[0]), float(x[-1]), min(n_knots, max(5, x.size // 2)))
    if knots_x.size < 2 or knots_x[-1] <= knots_x[0]:
        return RTWarp(
            run_id=run_id,
            knots_raw=np.array([rt_min, rt_max], dtype=np.float64),
            knots_aligned=np.array([rt_min, rt_max], dtype=np.float64),
            landmark_raw_rts=x,
            landmark_ref_rts=y,
            residual_mad_sec=0.0,
            is_identity=True,
        )

    # Adaptive LOWESS bandwidth: span at least 25% of gradient and cover >= 5 landmarks.
    bandwidth = max(0.25 * span, 4.0 * fwhm_sec)
    knots_shift = np.empty_like(knots_x)

    for k, kx in enumerate(knots_x):
        dists = np.abs(x - kx)
        # Ensure at least min(6, len(x)) neighbors have non-zero weight.
        k_th = min(max(6, x.size // 4), x.size)
        h = max(bandwidth, float(np.partition(dists, k_th - 1)[k_th - 1]) * 1.15)
        u = np.clip(dists / max(h, 1e-6), 0.0, 1.0)
        w = (1.0 - u**3) ** 3

        # 3-step IRLS (Huber-like bisquare weights) for local linear fit of shift(x).
        dx = x - kx
        beta0 = float(np.sum(w * shifts) / np.maximum(np.sum(w), 1e-12))
        beta1 = 0.0
        for _ in range(3):
            resid = shifts - (beta0 + beta1 * dx)
            s_mad = float(1.4826 * np.median(np.abs(resid))) + 1e-3
            rob_w = np.where(np.abs(resid) <= 2.5 * s_mad, 1.0, (2.5 * s_mad) / np.abs(resid))
            wt = w * rob_w
            sw = float(np.sum(wt))
            if sw <= 1e-12:
                break
            sx = float(np.sum(wt * dx))
            sxx = float(np.sum(wt * dx * dx))
            sy = float(np.sum(wt * shifts))
            sxy = float(np.sum(wt * dx * shifts))
            det = sw * sxx - sx * sx
            if det > 1e-10:
                beta0 = (sxx * sy - sx * sxy) / det
                beta1 = (sw * sxy - sx * sy) / det
            else:
                beta0 = sy / sw
                beta1 = 0.0
        knots_shift[k] = beta0

    knots_y = knots_x + knots_shift
    # Enforce strict monotonicity so aligned RT never folds backwards.
    min_slope = 0.25
    for k in range(1, knots_y.size):
        min_next = knots_y[k - 1] + min_slope * (knots_x[k] - knots_x[k - 1])
        if knots_y[k] < min_next:
            knots_y[k] = min_next

    warp = RTWarp(
        run_id=run_id,
        knots_raw=knots_x,
        knots_aligned=knots_y,
        landmark_raw_rts=x,
        landmark_ref_rts=y,
        residual_mad_sec=0.0,
        is_identity=False,
    )
    warped_x = np.asarray(warp.raw_to_aligned(x), dtype=np.float64)
    resid_mad = float(1.4826 * np.median(np.abs(warped_x - y)))
    warp.residual_mad_sec = resid_mad
    return warp


def fit_cohort_rt_warps(
    runs: list[MS1Run],
    grid: list[MassGridRow],
    metrology: StudyMetrology,
    *,
    max_landmarks: int = 400,
) -> list[RTWarp]:
    """Infer robust nonlinear monotonic RT warps across all runs from persistent landmarks."""
    n_runs = len(runs)
    rt_min = min((r.rt_range[0] for r in runs if r.n_scans > 0), default=0.0)
    rt_max = max((r.rt_range[1] for r in runs if r.n_scans > 0), default=1.0)
    rt_span = max(rt_max - rt_min, 1.0)

    if n_runs <= 1 or not grid:
        return [
            RTWarp(
                run_id=r.run_id,
                knots_raw=np.array([rt_min, rt_max], dtype=np.float64),
                knots_aligned=np.array([rt_min, rt_max], dtype=np.float64),
                landmark_raw_rts=np.empty(0, dtype=np.float64),
                landmark_ref_rts=np.empty(0, dtype=np.float64),
                residual_mad_sec=0.0,
                is_identity=True,
            )
            for r in runs
        ]

    non_blank_indices = [i for i, r in enumerate(runs) if r.role != InjectionRole.BLANK]
    ref_indices = non_blank_indices if len(non_blank_indices) >= 2 else list(range(n_runs))
    min_presence = max(2, int(np.ceil(0.6 * len(ref_indices))))

    # Rank candidate landmark rows by presence count and intensity.
    candidates = [
        row
        for row in grid
        if sum(1 for i in ref_indices if i in row.run_tracks) >= min_presence
    ]
    if len(candidates) < 8:
        min_presence = max(2, int(np.ceil(0.35 * len(ref_indices))))
        candidates = [
            row
            for row in grid
            if sum(1 for i in ref_indices if i in row.run_tracks) >= min_presence
        ]

    candidates.sort(key=lambda r: (r.n_runs_present, r.max_intensity), reverse=True)
    candidates = candidates[: max_landmarks * 2]

    per_run_raw: list[list[float]] = [[] for _ in range(n_runs)]
    per_run_ref: list[list[float]] = [[] for _ in range(n_runs)]

    n_accepted = 0
    for row in candidates:
        if n_accepted >= max_landmarks:
            break
        apices: dict[int, float] = {}
        for r_idx, tr in row.run_tracks.items():
            ap = _extract_dominant_apex_rt(runs[r_idx], tr, metrology)
            if ap is not None:
                apices[r_idx] = ap

        ref_apices = [apices[i] for i in ref_indices if i in apices]
        if len(ref_apices) < min_presence:
            continue

        ref_rt = float(np.median(ref_apices))
        spread_mad = float(1.4826 * np.median(np.abs(np.asarray(ref_apices) - ref_rt)))
        # Reject landmarks with wildly inconsistent elution across runs.
        if spread_mad > max(0.10 * rt_span, 30.0):
            continue

        for r_idx, ap_rt in apices.items():
            per_run_raw[r_idx].append(ap_rt)
            per_run_ref[r_idx].append(ref_rt)
        n_accepted += 1

    warps: list[RTWarp] = []
    for r_idx, run in enumerate(runs):
        raw_arr = np.asarray(per_run_raw[r_idx], dtype=np.float64)
        ref_arr = np.asarray(per_run_ref[r_idx], dtype=np.float64)
        warps.append(
            _fit_robust_monotone_warp(
                run_id=run.run_id,
                raw_rts=raw_arr,
                ref_rts=ref_arr,
                rt_min=rt_min,
                rt_max=rt_max,
                fwhm_sec=metrology.median_fwhm_sec,
            )
        )
    return warps


def build_aligned_rt_grid(
    runs: list[MS1Run],
    warps: list[RTWarp],
    metrology: StudyMetrology,
) -> np.ndarray:
    """Build a uniform aligned RT grid matching the study's scan resolution and FWHM."""
    mins: list[float] = []
    maxs: list[float] = []
    for run, warp in zip(runs, warps, strict=True):
        if run.n_scans > 0:
            w_rts = np.asarray(warp.raw_to_aligned(run.scan_rts_sec), dtype=np.float64)
            mins.append(float(w_rts[0]))
            maxs.append(float(w_rts[-1]))
    if not mins:
        return np.empty(0, dtype=np.float64)

    t0 = float(min(mins))
    t1 = float(max(maxs))
    dt_scan = 1.0 / max(metrology.scan_rate_hz, 0.1)
    # Keep at least ~6 points per FWHM and avoid oversampling beyond scan rate.
    dt_grid = float(np.clip(dt_scan, metrology.median_fwhm_sec / 20.0, metrology.median_fwhm_sec / 5.0))
    n_pts = max(2, int(np.ceil((t1 - t0) / max(dt_grid, 1e-3))) + 1)
    return np.linspace(t0, t1, n_pts, dtype=np.float64)


def materialize_cohort_tensor_fast(
    row: MassGridRow,
    warped_scan_rts: list[np.ndarray],
    aligned_rt_sec: np.ndarray,
    metrology: StudyMetrology,
) -> CohortEICTensor:
    """Warp one MassGridRow onto the aligned RT grid using pre-warped per-run scan RTs."""
    n_runs = len(warped_scan_rts)
    n_t = aligned_rt_sec.size
    intensities = np.zeros((n_runs, n_t), dtype=np.float32)
    mz_residuals_ppm = np.full((n_runs, n_t), np.nan, dtype=np.float32)

    dt_scan = 1.0 / max(metrology.scan_rate_hz, 0.1)
    max_gap_sec = max(2.5 * dt_scan, 0.45 * metrology.median_fwhm_sec)
    eps_rt = 0.5 * dt_scan

    if HAS_NUMBA and n_t >= 2:
        aligned_t0 = float(aligned_rt_sec[0])
        aligned_dt = float(aligned_rt_sec[1] - aligned_rt_sec[0])
        for r_idx, tr in row.run_tracks.items():
            w_rts = warped_scan_rts[r_idx][tr.scan_indices]
            materialize_run_track_jit(
                w_rts,
                tr.intensities.astype(np.float64, copy=False),
                tr.mzs,
                aligned_t0,
                aligned_dt,
                n_t,
                row.consensus_mz,
                max_gap_sec,
                eps_rt,
                intensities[r_idx],
                mz_residuals_ppm[r_idx],
            )
        return CohortEICTensor(
            track_id=row.track_id,
            consensus_mz=row.consensus_mz,
            aligned_rt_sec=aligned_rt_sec,
            normalized_time_u=aligned_rt_sec / max(metrology.median_fwhm_sec, 1e-3),
            intensities=intensities,
            mz_residuals_ppm=mz_residuals_ppm,
        )

    for r_idx, tr in row.run_tracks.items():
        w_rts = warped_scan_rts[r_idx][tr.scan_indices]
        vals = tr.intensities.astype(np.float64)
        mzs = tr.mzs

        if w_rts.size == 1:
            idx = int(np.searchsorted(aligned_rt_sec, w_rts[0]))
            if 0 <= idx < n_t and abs(aligned_rt_sec[idx] - w_rts[0]) <= max_gap_sec:
                intensities[r_idx, idx] = np.float32(vals[0])
                mz_residuals_ppm[r_idx, idx] = np.float32(
                    (mzs[0] - row.consensus_mz) / row.consensus_mz * 1e6
                )
            continue

        gap_splits = np.flatnonzero(np.diff(w_rts) > max_gap_sec) + 1
        seg_starts = np.concatenate(([0], gap_splits))
        seg_ends = np.concatenate((gap_splits, [w_rts.size]))

        for s_st, s_en in zip(seg_starts, seg_ends, strict=True):
            seg_t = w_rts[s_st:s_en]
            seg_v = vals[s_st:s_en]
            seg_m = mzs[s_st:s_en]

            lo = int(np.searchsorted(aligned_rt_sec, seg_t[0] - eps_rt, side="left"))
            hi = int(np.searchsorted(aligned_rt_sec, seg_t[-1] + eps_rt, side="right"))
            if hi <= lo:
                continue

            if seg_t.size == 1:
                g_sub = aligned_rt_sec[lo:hi]
                nearest = lo + int(np.argmin(np.abs(g_sub - seg_t[0])))
                intensities[r_idx, nearest] = np.float32(seg_v[0])
                mz_residuals_ppm[r_idx, nearest] = np.float32(
                    (seg_m[0] - row.consensus_mz) / row.consensus_mz * 1e6
                )
            else:
                pad_t = np.concatenate(([seg_t[0] - eps_rt], seg_t, [seg_t[-1] + eps_rt]))
                pad_v = np.concatenate(([0.0], seg_v, [0.0]))
                interp_v = np.interp(aligned_rt_sec[lo:hi], pad_t, pad_v)
                interp_m = np.interp(aligned_rt_sec[lo:hi], seg_t, seg_m)

                pos = interp_v > 0.0
                intensities[r_idx, lo:hi] = np.maximum(intensities[r_idx, lo:hi], interp_v.astype(np.float32))
                res_ppm = ((interp_m - row.consensus_mz) / row.consensus_mz * 1e6).astype(np.float32)
                sub_res = mz_residuals_ppm[r_idx, lo:hi]
                sub_res[pos] = res_ppm[pos]
                mz_residuals_ppm[r_idx, lo:hi] = sub_res

    return CohortEICTensor(
        track_id=row.track_id,
        consensus_mz=row.consensus_mz,
        aligned_rt_sec=aligned_rt_sec,
        normalized_time_u=aligned_rt_sec / max(metrology.median_fwhm_sec, 1e-3),
        intensities=intensities,
        mz_residuals_ppm=mz_residuals_ppm,
    )


def materialize_cohort_tensor(
    row: MassGridRow,
    runs: list[MS1Run],
    warps: list[RTWarp],
    aligned_rt_sec: np.ndarray,
    metrology: StudyMetrology,
) -> CohortEICTensor:
    """Warp one MassGridRow across all N runs onto the aligned RT grid without bridging scan gaps."""
    warped_scan_rts = [
        np.asarray(warp.raw_to_aligned(run.scan_rts_sec), dtype=np.float64)
        for run, warp in zip(runs, warps, strict=True)
    ]
    return materialize_cohort_tensor_fast(row, warped_scan_rts, aligned_rt_sec, metrology)


def iter_cohort_tensors(
    runs: list[MS1Run],
    grid: list[MassGridRow],
    warps: list[RTWarp],
    metrology: StudyMetrology,
) -> Iterator[CohortEICTensor]:
    """Stream aligned 2D CohortEICTensor objects track-by-track to bound RAM usage."""
    aligned_rt = build_aligned_rt_grid(runs, warps, metrology)
    warped_scan_rts = [
        np.asarray(warp.raw_to_aligned(run.scan_rts_sec), dtype=np.float64)
        for run, warp in zip(runs, warps, strict=True)
    ]
    for row in grid:
        yield materialize_cohort_tensor_fast(row, warped_scan_rts, aligned_rt, metrology)
