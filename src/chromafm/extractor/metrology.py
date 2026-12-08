"""Self-calibrating instrument metrology estimated directly from raw centroided mzML scans.

Eliminates manual ppm, noise-threshold, and peak-width parameters by inferring:
  1. Empirical mass error sigma_mz(m/z) and analyzer scaling exponent from consecutive-scan pairs.
  2. Local baseline noise floor via Median Absolute Deviation (MAD).
  3. Characteristic chromatographic width FWHM_0(t) directly via non-parametric half-max crossings.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromafm.corpus.schema import InjectionRole
from chromafm.extractor.io import MS1Run

_HALF_DIFF_SIGMA_FACTOR = 0.9538725524089397  # 0.67448975 * sqrt(2) for |N(0, 2*sigma^2)|


@dataclass(frozen=True)
class StudyMetrology:
    """Data-driven physical parameters automatically inferred for one study/assay."""

    mass_error_ppm_median: float
    mass_error_ppm_p95: float
    noise_floor_mad: float
    median_fwhm_sec: float
    scan_rate_hz: float
    analyzer_scaling_exponent: float  # ~0.5 for Orbitrap, ~0.0 for TOF, ~1.0 for FT-ICR

    def expected_mz_sigma_da(self, mz: np.ndarray | float) -> np.ndarray | float:
        """Return expected 1-sigma mass tolerance in Daltons at a given m/z."""
        mz_arr = np.asarray(mz, dtype=np.float64)
        base_da = (self.mass_error_ppm_median * 1e-6) * mz_arr
        result = base_da * (np.maximum(mz_arr, 1.0) / 400.0) ** self.analyzer_scaling_exponent
        if np.ndim(mz) == 0:
            return float(result)
        return result

    def mz_tolerance_da(self, mz: np.ndarray | float, n_sigma: float = 4.0) -> np.ndarray | float:
        """Return calibrated half-window tolerance in Daltons covering low-intensity ion jitter.

        Combines n_sigma * sigma_med with p95 empirical error and a 3.0 ppm HRMS floor so
        ultra-precise bright Orbitrap peaks (0.5 ppm) do not shatter weak/tail centroids (3-5 ppm)
        into fragmented duplicate mass tracks.
        """
        sigma = np.asarray(self.expected_mz_sigma_da(mz), dtype=np.float64)
        mz_arr = np.asarray(mz, dtype=np.float64)
        p95_da = (
            (self.mass_error_ppm_p95 * 1e-6)
            * mz_arr
            * (np.maximum(mz_arr, 1.0) / 400.0) ** self.analyzer_scaling_exponent
        )
        floor_da = np.maximum(0.0008, 3.0e-6 * mz_arr)
        tol = np.maximum(np.maximum(n_sigma * sigma, 1.8 * p95_da), floor_da)
        if np.ndim(mz) == 0:
            return float(tol)
        return tol


def _select_calibration_runs(runs: list[MS1Run], max_runs: int = 10) -> list[MS1Run]:
    """Select representative non-blank runs (prioritizing pooled QCs & biologicals)."""
    valid = [r for r in runs if r.n_scans >= 5 and r.n_centroids > 0]
    if not valid:
        raise ValueError("Cannot estimate metrology: no runs with valid MS1 scans.")

    non_blank = [r for r in valid if r.role != InjectionRole.BLANK]
    pool = non_blank if non_blank else valid

    qcs = [r for r in pool if r.role == InjectionRole.POOLED_QC]
    others = [r for r in pool if r.role != InjectionRole.POOLED_QC]

    selected: list[MS1Run] = []
    if qcs:
        qc_idx = np.linspace(0, len(qcs) - 1, min(len(qcs), max_runs // 2 or 1), dtype=int)
        selected.extend(qcs[i] for i in qc_idx)

    rem = max_runs - len(selected)
    if rem > 0 and others:
        oth_idx = np.linspace(0, len(others) - 1, min(len(others), rem), dtype=int)
        selected.extend(others[i] for i in oth_idx)

    return selected


def _estimate_scan_rate_hz(runs: list[MS1Run]) -> float:
    """Estimate median MS1 scan acquisition frequency in Hz."""
    dts: list[np.ndarray] = []
    for run in runs:
        if run.n_scans >= 2:
            diff = np.diff(run.scan_rts_sec)
            diff = diff[diff > 0.0]
            if diff.size > 0:
                dts.append(diff)
    if not dts:
        return 1.0
    dt_med = float(np.median(np.concatenate(dts)))
    return float(1.0 / max(dt_med, 1e-4))


def _estimate_noise_floor_mad(runs: list[MS1Run]) -> float:
    """Estimate robust baseline+spread noise scale from lower-tail centroid intensities.

    Uses `med + 1.4826 * MAD` on the lower 60% of centroids so truncated detector baselines
    (e.g. Agilent Q-TOF electronic grass cut off around 250-400 counts) are never underestimated
    by 3x as `0.5 * med`.
    """
    estimates: list[float] = []
    for run in runs:
        if run.n_centroids < 10:
            continue
        ints = run.intensity.astype(np.float64)
        q60 = float(np.percentile(ints, 60.0))
        low = ints[ints <= q60]
        if low.size < 5:
            low = ints
        med = float(np.median(low))
        mad = float(1.4826 * np.median(np.abs(low - med)))
        estimates.append(max(med + mad, 1.0))
    return float(np.median(estimates)) if estimates else 1.0


def _header_analyzer_exponent(runs: list[MS1Run]) -> float:
    """Fallback analyzer scaling exponent inferred from PSI-MS headers."""
    counts: dict[str, int] = {}
    for run in runs:
        if run.mass_analyzer != "unknown":
            counts[run.mass_analyzer] = counts.get(run.mass_analyzer, 0) + 1
    if not counts:
        return 0.25
    dominant = max(counts, key=counts.__getitem__)
    return {
        "orbitrap": 0.5,
        "fticr": 1.0,
        "qtof": 0.0,
        "timstof": 0.0,
    }.get(dominant, 0.25)


def _estimate_mass_error_and_scaling(
    runs: list[MS1Run],
    *,
    initial_screen_ppm: float = 35.0,
    top_k_per_scan: int = 120,
) -> tuple[float, float, float]:
    """Estimate (mass_error_ppm_median_at_400, mass_error_ppm_p95_at_400, scaling_exponent).

    Matches high-intensity centroids across consecutive MS1 scans without knowing chemical formulas.
    """
    pair_mzs: list[np.ndarray] = []
    pair_ppms: list[np.ndarray] = []

    for run in runs:
        n_scans = run.n_scans
        if n_scans < 2:
            continue
        # Sample up to 250 scan pairs per run evenly across the gradient for O(1) speed.
        step = max(1, (n_scans - 1) // 250)
        for s in range(0, n_scans - 1, step):
            mz_a, int_a = run.scan_slice(s)
            mz_b, int_b = run.scan_slice(s + 1)
            if mz_a.size < 2 or mz_b.size < 2:
                continue

            if mz_a.size > top_k_per_scan:
                top_idx = np.argpartition(int_a, -top_k_per_scan)[-top_k_per_scan:]
                mz_a = mz_a[top_idx]
                int_a = int_a[top_idx]

            # Nearest neighbor lookup in scan s+1 (mz_b is sorted ascending).
            idx_right = np.searchsorted(mz_b, mz_a, side="left")
            idx_right_clipped = np.minimum(idx_right, mz_b.size - 1)
            idx_left_clipped = np.maximum(idx_right - 1, 0)

            diff_right = np.abs(mz_b[idx_right_clipped] - mz_a)
            diff_left = np.abs(mz_b[idx_left_clipped] - mz_a)
            choose_left = diff_left < diff_right
            best_idx = np.where(choose_left, idx_left_clipped, idx_right_clipped)
            best_diff = np.where(choose_left, diff_left, diff_right)

            ppm = (best_diff / mz_a) * 1e6
            # Require intensity coherence between consecutive scans to reject accidental matches.
            int_ratio = int_b[best_idx] / np.maximum(int_a, 1e-6)
            valid = (ppm <= initial_screen_ppm) & (int_ratio >= 0.25) & (int_ratio <= 4.0)
            if np.any(valid):
                pair_mzs.append(mz_a[valid])
                pair_ppms.append(ppm[valid])

    fallback_exp = _header_analyzer_exponent(runs)
    if not pair_mzs:
        return 3.0, 8.0, fallback_exp

    all_mz = np.concatenate(pair_mzs)
    all_ppm = np.concatenate(pair_ppms)
    if all_mz.size < 20:
        sig = max(float(np.median(all_ppm)) / _HALF_DIFF_SIGMA_FACTOR, 0.5)
        p95 = max(float(np.percentile(all_ppm, 95.0)) / np.sqrt(2.0), sig * 1.8)
        return sig, p95, fallback_exp

    # First-pass robust median sigma to reject accidental random-neighbor pairings (up to 35 ppm)
    # that otherwise inflate p95 and distort the analyzer scaling regression on noisy/profile runs.
    prelim_sigma = max(float(np.median(all_ppm)) / _HALF_DIFF_SIGMA_FACTOR, 0.5)
    inlier_cap_ppm = max(6.0 * prelim_sigma, 15.0)
    inlier_mask = all_ppm <= inlier_cap_ppm
    if int(np.sum(inlier_mask)) >= 20:
        all_mz = all_mz[inlier_mask]
        all_ppm = all_ppm[inlier_mask]

    # Try empirical regression of log(sigma_ppm) vs log(m/z / 400) across m/z quantile bins.
    mz_min, mz_max = float(np.percentile(all_mz, 5.0)), float(np.percentile(all_mz, 95.0))
    exponent = fallback_exp
    if mz_max / max(mz_min, 1.0) >= 1.8 and all_mz.size >= 150:
        n_bins = min(6, max(3, all_mz.size // 40))
        edges = np.quantile(all_mz, np.linspace(0.0, 1.0, n_bins + 1))
        bin_x: list[float] = []
        bin_y: list[float] = []
        for b in range(n_bins):
            if b < n_bins - 1:
                m = (all_mz >= edges[b]) & (all_mz < edges[b + 1])
            else:
                m = (all_mz >= edges[b]) & (all_mz <= edges[b + 1])
            if int(np.sum(m)) >= 20:
                med_ppm = float(np.median(all_ppm[m]))
                if med_ppm > 1e-3:
                    bin_x.append(float(np.log(np.median(all_mz[m]) / 400.0)))
                    bin_y.append(float(np.log(med_ppm / _HALF_DIFF_SIGMA_FACTOR)))
        if len(bin_x) >= 3:
            # Robust Theil-Sen median pairwise slope
            slopes: list[float] = []
            for i in range(len(bin_x)):
                for j in range(i + 1, len(bin_x)):
                    dx = bin_x[j] - bin_x[i]
                    if abs(dx) > 0.15:
                        slopes.append((bin_y[j] - bin_y[i]) / dx)
            if slopes:
                raw_slope = float(np.median(slopes))
                exponent = float(np.clip(raw_slope, 0.0, 1.0))

    # Normalize errors to reference m/z = 400 Da using the inferred exponent.
    scale = (np.maximum(all_mz, 1.0) / 400.0) ** exponent
    norm_ppm = all_ppm / np.maximum(scale, 1e-6)

    sigma_med = max(float(np.median(norm_ppm)) / _HALF_DIFF_SIGMA_FACTOR, 0.5)
    raw_p95 = float(np.percentile(norm_ppm, 95.0)) / np.sqrt(2.0)
    # Guard p95 against residual outlier mixtures so tolerance never explodes to >4x sigma_med.
    sigma_p95 = float(np.clip(raw_p95, sigma_med * 1.5, sigma_med * 4.0))
    return sigma_med, sigma_p95, exponent


def _estimate_median_fwhm_sec(
    runs: list[MS1Run],
    metrology_sigma_fn,
    noise_floor: float,
    scan_rate_hz: float,
    *,
    max_seeds_per_run: int = 80,
) -> float:
    """Measure non-parametric empirical FWHM directly on high-SNR landmark traces."""
    dt_med = 1.0 / max(scan_rate_hz, 1e-3)
    fwhms: list[float] = []

    for run in runs[:4]:
        if run.n_scans < 8 or run.n_centroids < 20:
            continue
        rts = run.scan_rts_sec
        rt_span = float(rts[-1] - rts[0])
        if rt_span <= 0.0:
            continue

        # Seed from the highest-intensity centroids across the run.
        n_take = min(run.n_centroids, max_seeds_per_run * 10)
        top_idx = np.argpartition(run.intensity, -n_take)[-n_take:]
        top_idx = top_idx[np.argsort(run.intensity[top_idx])[::-1]]

        used_mzs: list[float] = []
        # Map flat centroid indices back to scan indices via searchsorted on offsets.
        for flat_i in top_idx:
            if len(used_mzs) >= max_seeds_per_run:
                break
            mz0 = float(run.mz[flat_i])
            tol = float(metrology_sigma_fn(mz0)) * 3.5
            if any(abs(mz0 - prev) <= tol * 1.5 for prev in used_mzs):
                continue
            used_mzs.append(mz0)

            # Extract quick EIC around mz0 across all scans.
            eic = np.zeros(run.n_scans, dtype=np.float64)
            for s in range(run.n_scans):
                mz_s, int_s = run.scan_slice(s)
                if mz_s.size == 0:
                    continue
                lo = int(np.searchsorted(mz_s, mz0 - tol, side="left"))
                hi = int(np.searchsorted(mz_s, mz0 + tol, side="right"))
                if hi > lo:
                    eic[s] = float(np.max(int_s[lo:hi]))

            apex_idx = int(np.argmax(eic))
            apex_val = float(eic[apex_idx])
            if apex_val < max(10.0 * noise_floor, 100.0):
                continue

            # Reject persistent solvent/background contaminants spanning > 40% of the run above 50% max.
            half_max = 0.5 * apex_val
            if int(np.sum(eic >= half_max)) > 0.4 * run.n_scans:
                continue

            # Walk left from apex to half-max crossing with linear interpolation.
            left_rt: float | None = None
            for i in range(apex_idx, 0, -1):
                if eic[i - 1] < half_max <= eic[i]:
                    denom = eic[i] - eic[i - 1]
                    frac = (half_max - eic[i - 1]) / denom if denom > 0 else 0.5
                    left_rt = float(rts[i - 1] + frac * (rts[i] - rts[i - 1]))
                    break
            # Walk right from apex to half-max crossing with linear interpolation.
            right_rt: float | None = None
            for i in range(apex_idx, run.n_scans - 1):
                if eic[i] >= half_max > eic[i + 1]:
                    denom = eic[i] - eic[i + 1]
                    frac = (eic[i] - half_max) / denom if denom > 0 else 0.5
                    right_rt = float(rts[i] + frac * (rts[i + 1] - rts[i]))
                    break

            if left_rt is not None and right_rt is not None:
                width = right_rt - left_rt
                # Physical guard: at least 1.5 scans wide and <= 25% of total gradient.
                if 1.5 * dt_med <= width <= 0.25 * rt_span:
                    fwhms.append(width)

    if not fwhms:
        return max(5.0 * dt_med, 4.0)
    return float(np.median(fwhms))


def estimate_study_metrology(runs: list[MS1Run], *, max_calibration_runs: int = 10) -> StudyMetrology:
    """Automatically estimate all physical instrument & chromatographic parameters from raw runs."""
    cal_runs = _select_calibration_runs(runs, max_runs=max_calibration_runs)
    scan_rate_hz = _estimate_scan_rate_hz(cal_runs)
    noise_floor_mad = _estimate_noise_floor_mad(cal_runs)
    ppm_med, ppm_p95, scaling_exp = _estimate_mass_error_and_scaling(cal_runs)

    # Temporary StudyMetrology to expose expected_mz_sigma_da for FWHM trace extraction.
    provisional = StudyMetrology(
        mass_error_ppm_median=ppm_med,
        mass_error_ppm_p95=ppm_p95,
        noise_floor_mad=noise_floor_mad,
        median_fwhm_sec=5.0,
        scan_rate_hz=scan_rate_hz,
        analyzer_scaling_exponent=scaling_exp,
    )
    median_fwhm = _estimate_median_fwhm_sec(
        cal_runs,
        provisional.expected_mz_sigma_da,
        noise_floor_mad,
        scan_rate_hz,
    )
    return StudyMetrology(
        mass_error_ppm_median=ppm_med,
        mass_error_ppm_p95=ppm_p95,
        noise_floor_mad=noise_floor_mad,
        median_fwhm_sec=median_fwhm,
        scan_rate_hz=scan_rate_hz,
        analyzer_scaling_exponent=scaling_exp,
    )
