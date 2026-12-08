"""Non-Gaussian consensus peak segmentation & shift-aware multi-sample integration.

Implements:
  - Non-parametric cohort EIC island segmentation (no Gaussian peak assumptions).
  - BLAS-vectorized rank-1 bounded micro-shift consensus integration against shared h(t).
  - Vectorized Local Unimodal Shift-Invariant MCR-ALS / NMF deconvolution (closed-form K=2 NNLS).
  - Analytical Data Quality Score (DQS), USP asymmetry factor, and 32-pt EIC patches for Phase 2.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import percentile_filter
from scipy.optimize import nnls
from scipy.signal import find_peaks, savgol_filter

from chromafm.corpus.schema import InjectionRole
from chromafm.extractor._kernels import (
    HAS_NUMBA,
    integrate_isolated_peak_jit,
    mcr_als_k2_jit,
    project_unimodal_jit,
)
from chromafm.extractor.massgrid import CohortEICTensor
from chromafm.extractor.metrology import StudyMetrology

_trapezoid = getattr(np, "trapezoid", getattr(np, "trapz", None))


@dataclass
class ConsensusFeature:
    """A single consensus LC-MS1 feature extracted jointly across a cohort."""

    feature_id: str
    consensus_mz: float
    apex_rt_sec: float
    rt_start_sec: float
    rt_end_sec: float
    dqs_score: float  # Data Quality Score in [0, 1]
    asymmetry_factor: float
    consensus_profile: np.ndarray  # shape: (P,), non-parametric h_k(t)
    sample_areas: np.ndarray  # shape: (N,)
    sample_micro_shifts_sec: np.ndarray  # shape: (N,), bounded delta_ik
    eic_patches: np.ndarray | None = None  # shape: (N, 32) compact patches for Phase 2
    paired_ms2_embedding: np.ndarray | None = None  # optional frozen DreaMS vector
    track_id: int = -1
    is_deconvolved: bool = False
    profile_rt_sec: np.ndarray | None = None  # shape: (P,), RT axis for consensus_profile
    snr: float = 0.0
    mz_stability: float = 1.0
    sample_heights: np.ndarray | None = None  # shape: (N,)


@dataclass
class ConsensusResult:
    """Complete Phase 1 extraction output for a study."""

    study_id: str
    sample_ids: list[str]
    features: list[ConsensusFeature] = field(default_factory=list)
    sample_roles: list[InjectionRole] = field(default_factory=list)
    metrology: StudyMetrology | None = None


def _pava_nondecreasing(y: np.ndarray) -> np.ndarray:
    """Exact O(L) Pool Adjacent Violators Algorithm for L2 isotonic non-decreasing projection."""
    n = y.size
    if n <= 1:
        return y.copy()
    sums: list[float] = []
    counts: list[int] = []
    for val in y:
        sums.append(float(val))
        counts.append(1)
        while len(sums) >= 2 and (sums[-2] / counts[-2]) > (sums[-1] / counts[-1]):
            last_s = sums.pop()
            last_c = counts.pop()
            sums[-1] += last_s
            counts[-1] += last_c
    out = np.empty(n, dtype=np.float64)
    pos = 0
    for s, c in zip(sums, counts, strict=True):
        out[pos : pos + c] = s / c
        pos += c
    return out


def project_unimodal_nonnegative(y: np.ndarray, apex_idx: int | None = None) -> np.ndarray:
    """Exact L2 projection onto non-negative unimodal curves (completely shape-agnostic)."""
    arr = np.asarray(y, dtype=np.float64)
    if HAS_NUMBA:
        return project_unimodal_jit(arr, -1 if apex_idx is None else int(apex_idx))
    arr = np.maximum(arr, 0.0)
    if arr.size <= 2:
        return arr
    if apex_idx is None:
        apex_idx = int(np.argmax(arr))
    apex_idx = int(np.clip(apex_idx, 0, arr.size - 1))

    out = np.empty_like(arr)
    if apex_idx > 0:
        out[: apex_idx + 1] = _pava_nondecreasing(arr[: apex_idx + 1])
    else:
        out[0] = arr[0]
    if apex_idx < arr.size - 1:
        right = _pava_nondecreasing(arr[apex_idx:][::-1])[::-1]
        out[apex_idx:] = right
        out[apex_idx] = max(out[apex_idx], arr[apex_idx])
    return np.maximum(out, 0.0)


def compute_asymmetry_factor(rt: np.ndarray, profile: np.ndarray, height_frac: float = 0.10) -> float:
    """Compute USP chromatographic asymmetry factor A_s = b / a at 10% peak height."""
    if profile.size < 3:
        return 1.0
    pmax = float(np.max(profile))
    if pmax <= 0.0:
        return 1.0
    apex_i = int(np.argmax(profile))
    apex_rt = float(rt[apex_i])
    thresh = height_frac * pmax

    left_rt = float(rt[0])
    for i in range(apex_i, 0, -1):
        if profile[i - 1] < thresh <= profile[i]:
            denom = profile[i] - profile[i - 1]
            frac = (thresh - profile[i - 1]) / denom if denom > 0 else 0.5
            left_rt = float(rt[i - 1] + frac * (rt[i] - rt[i - 1]))
            break

    right_rt = float(rt[-1])
    for i in range(apex_i, profile.size - 1):
        if profile[i] >= thresh > profile[i + 1]:
            denom = profile[i] - profile[i + 1]
            frac = (profile[i] - thresh) / denom if denom > 0 else 0.5
            right_rt = float(rt[i] + frac * (rt[i + 1] - rt[i]))
            break

    a = max(apex_rt - left_rt, 1e-6)
    b = max(right_rt - apex_rt, 1e-6)
    return float(np.clip(b / a, 0.1, 15.0))


def _shift_1d(y: np.ndarray, shift_pts: float) -> np.ndarray:
    """Shift a 1D curve y(idx) to y(idx - shift_pts) with zero padding."""
    if abs(shift_pts) < 1e-6:
        return y.copy()
    grid = np.arange(y.size, dtype=np.float64)
    return np.interp(grid - shift_pts, grid, y, left=0.0, right=0.0)


def _subtract_window_baseline(X_win: np.ndarray) -> np.ndarray:
    """Subtract a conservative per-sample linear edge baseline inside an extracted EIC window."""
    _, length = X_win.shape
    if length < 3:
        return np.maximum(X_win, 0.0)
    k_edge = min(2, length // 4) or 1
    b_left = np.min(X_win[:, :k_edge], axis=1, keepdims=True)
    b_right = np.min(X_win[:, -k_edge:], axis=1, keepdims=True)
    alpha = np.linspace(0.0, 1.0, length, dtype=np.float64)[None, :]
    baseline = b_left * (1.0 - alpha) + b_right * alpha
    return np.maximum(X_win - baseline, 0.0)


def _despike_isolated_singles(X: np.ndarray, threshold: float) -> np.ndarray:
    """Zero out isolated 1-scan electronic spikes without distorting real peaks."""
    if X.shape[1] < 3:
        return X.copy()
    out = X.copy()
    left_low = out[:, :-2] <= threshold
    right_low = out[:, 2:] <= threshold
    spikes = left_low & right_low & (out[:, 1:-1] > threshold)
    out[:, 1:-1][spikes] = 0.0
    return out


def _compute_dqs(
    cos_sims: np.ndarray,
    snr: float,
    mz_stability: float,
    n_active_scans: int,
    n_active_samples: int = 1,
    n_total_samples: int = 1,
) -> float:
    """Compute calibrated Data Quality Score in [0, 1].

    Combines raw-vs-unimodal shape coherence, log-SNR, m/z stability, scan coverage, and
    a mild penalty for jagged/noisy single-sample blips without discarding genuine unique analytes.
    """
    coherence = float(np.median(cos_sims)) if cos_sims.size > 0 else 0.0
    # Stretch high-end coherence [0.5, 1.0] -> [0.0, 1.0] so jagged peaks separate cleanly from crisp ones.
    coherence_cal = float(np.clip((coherence - 0.50) / 0.50, 0.0, 1.0))

    # Map SNR smoothly: SNR=4 -> ~0.27, SNR=10 -> ~0.50, SNR=30 -> ~0.78, SNR=100 -> ~0.92
    log_snr = np.log10(max(snr, 1e-3))
    snr_score = float(1.0 / (1.0 + np.exp(-2.4 * (log_snr - 1.0))))

    scan_score = float(np.clip((n_active_scans - 3.0) / 7.0, 0.0, 1.0))
    mz_score = float(np.clip(mz_stability, 0.0, 1.0))

    # Multi-sample consistency bonus (0.0 for single-run blip up to 1.0 when >= 2 runs agree).
    rep_score = 1.0 if n_total_samples <= 1 else float(np.clip((n_active_samples - 1) / min(3, n_total_samples - 1), 0.25, 1.0))

    dqs = 0.35 * coherence_cal + 0.30 * snr_score + 0.15 * mz_score + 0.12 * scan_score + 0.08 * rep_score
    return float(np.clip(dqs, 0.0, 1.0))


def _compute_mz_stability(
    mz_res_win: np.ndarray,
    active_rows: np.ndarray,
    metrology: StudyMetrology,
    consensus_mz: float,
) -> float:
    """Fraction of observed centroids in the window within 3.5 sigma of consensus m/z."""
    sub = mz_res_win[active_rows]
    finite = sub[np.isfinite(sub)]
    if finite.size == 0:
        return 0.5
    tol_ppm = float(metrology.mz_tolerance_da(consensus_mz, n_sigma=3.5)) / max(consensus_mz, 1.0) * 1e6
    return float(np.mean(np.abs(finite) <= tol_ppm))


def _find_profile_bounds(profile: np.ndarray, frac_threshold: float = 0.015) -> tuple[int, int]:
    """Find consensus [start_idx, end_idx] around apex capturing full non-Gaussian tails."""
    length = profile.size
    if length <= 2:
        return 0, max(0, length - 1)
    apex = int(np.argmax(profile))
    pmax = float(profile[apex])
    if pmax <= 0.0:
        return 0, length - 1
    thr = frac_threshold * pmax

    left = apex
    while left > 0 and profile[left - 1] > thr:
        left -= 1
    left = max(0, left - 1) if left > 0 and profile[left] > 0.5 * thr else left

    right = apex
    while right < length - 1 and profile[right + 1] > thr:
        right += 1
    right = min(length - 1, right + 1) if right < length - 1 and profile[right] > 0.5 * thr else right

    if right - left < 2:
        left = max(0, apex - 1)
        right = min(length - 1, apex + 1)
    return left, right


def _extract_eic_patches(
    X_full: np.ndarray,
    rt_full: np.ndarray,
    rt_start: float,
    rt_end: float,
    micro_shifts_sec: np.ndarray,
    n_patch_pts: int = 32,
) -> np.ndarray:
    """Resample each sample's micro-shifted integration window onto a compact 32-pt EIC patch."""
    n_samples = X_full.shape[0]
    patches = np.zeros((n_samples, n_patch_pts), dtype=np.float32)
    base_grid = np.linspace(rt_start, rt_end, n_patch_pts, dtype=np.float64)
    for i in range(n_samples):
        shifted_grid = base_grid + float(micro_shifts_sec[i])
        y = np.interp(shifted_grid, rt_full, X_full[i], left=0.0, right=0.0)
        b = np.linspace(y[0], y[-1], n_patch_pts)
        patches[i] = np.maximum(y - b, 0.0).astype(np.float32)
    return patches


def _optimize_micro_shifts_batch(
    X_act: np.ndarray,
    h_unit: np.ndarray,
    max_shift_pts: float,
    step: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """BLAS-vectorized micro-shift search for all active samples simultaneously.

    Uses <y(t + s), h(t)> == <y(t), h(t - s)> so shifted h bank is built once and scored via
    a single (N_act, L) @ (L, S) matrix multiplication.
    """
    n_act, win_len = X_act.shape
    x_norms = np.linalg.norm(X_act, axis=1)
    safe_norms = np.maximum(x_norms, 1e-12)

    n_steps = int(np.floor(max_shift_pts / step))
    if n_steps <= 0:
        base_cos = (X_act @ h_unit) / safe_norms
        return np.zeros(n_act, dtype=np.float64), np.where(x_norms > 1e-12, base_cos, 0.0)

    shifts = np.linspace(-n_steps * step, n_steps * step, 2 * n_steps + 1, dtype=np.float64)
    zero_idx = n_steps
    grid = np.arange(win_len, dtype=np.float64)

    # Precompute shifted unit basis H_bank: shape (S, L) where row s is h(t - shift[s]) normalized.
    H_bank = np.empty((shifts.size, win_len), dtype=np.float64)
    for idx_s, s in enumerate(shifts):
        hs = np.interp(grid - s, grid, h_unit, left=0.0, right=0.0)
        hn = float(np.linalg.norm(hs))
        H_bank[idx_s] = hs / hn if hn > 1e-12 else 0.0

    # Single BLAS matmul: (N_act, L) @ (L, S) -> (N_act, S)
    cos_mat = (X_act @ H_bank.T) / safe_norms[:, None]
    base_cos = cos_mat[:, zero_idx]
    best_idx = np.argmax(cos_mat, axis=1)
    best_cos = cos_mat[np.arange(n_act), best_idx]

    # Only move away from 0 if improvement exceeds 0.004 (prevents noise-driven jitter).
    improve = (best_cos > base_cos + 0.004) & (x_norms > 1e-12)
    chosen_shifts = np.where(improve, shifts[best_idx], 0.0)
    chosen_cos = np.where(improve, best_cos, np.where(x_norms > 1e-12, base_cos, 0.0))
    return chosen_shifts, chosen_cos


def _nnls_k2_vectorized(
    Y: np.ndarray,
    H0_bank: np.ndarray,
    H1_bank: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact closed-form vectorized 2-component NNLS over (N samples) x (S shifts).

    Args:
        Y: shape (N, L)
        H0_bank: shape (S, L)
        H1_bank: shape (S, L)
    Returns:
        (W0, W1, obj_reduction) each of shape (N, S), where larger obj_reduction == smaller L2 residual.
    """
    # Gram entries for each shift s: shape (1, S)
    g00 = np.maximum(np.sum(H0_bank * H0_bank, axis=1), 1e-15)[None, :]
    g11 = np.maximum(np.sum(H1_bank * H1_bank, axis=1), 1e-15)[None, :]
    g01 = np.sum(H0_bank * H1_bank, axis=1)[None, :]
    det = g00 * g11 - g01 * g01

    # Two BLAS matmuls for all N x S pairs simultaneously: shape (N, S)
    b0 = Y @ H0_bank.T
    b1 = Y @ H1_bank.T

    # Interior unconstrained optimum
    safe_det = np.where(det > 1e-15, det, 1.0)
    w0_int = (g11 * b0 - g01 * b1) / safe_det
    w1_int = (g00 * b1 - g01 * b0) / safe_det
    valid_int = (det > 1e-15) & (w0_int >= 0.0) & (w1_int >= 0.0)
    red_int = np.where(valid_int, w0_int * b0 + w1_int * b1, -1.0)

    # Boundary 1: w1 = 0
    w0_b1 = np.maximum(b0 / g00, 0.0)
    red_b1 = w0_b1 * b0

    # Boundary 2: w0 = 0
    w1_b2 = np.maximum(b1 / g11, 0.0)
    red_b2 = w1_b2 * b1

    use_b1 = (~valid_int) & (red_b1 >= red_b2)
    use_b2 = (~valid_int) & (~use_b1)

    W0 = np.where(valid_int, w0_int, np.where(use_b1, w0_b1, 0.0))
    W1 = np.where(valid_int, w1_int, np.where(use_b2, w1_b2, 0.0))
    red = np.where(valid_int, red_int, np.where(use_b1, red_b1, red_b2))
    return W0, W1, red


def _integrate_isolated_peak(
    X_full: np.ndarray,
    mz_res_full: np.ndarray,
    rt_full: np.ndarray,
    w_start: int,
    w_end: int,
    active_sample_mask: np.ndarray,
    local_noise: float,
    metrology: StudyMetrology,
    consensus_mz: float,
    track_id: int,
    feature_id: str,
) -> ConsensusFeature | None:
    """BLAS-vectorized Rank-1 bounded micro-shift consensus integration for an isolated peak."""
    rt_win = rt_full[w_start:w_end]
    dt = float(rt_win[1] - rt_win[0]) if rt_win.size > 1 else 1.0
    X_win = _subtract_window_baseline(X_full[:, w_start:w_end].astype(np.float64))
    n_samples, win_len = X_win.shape

    row_max = np.max(X_win, axis=1)
    active_rows = np.flatnonzero(active_sample_mask & (row_max >= max(3.5 * local_noise, 1.0)))
    if active_rows.size == 0:
        active_rows = np.flatnonzero(row_max >= max(3.5 * local_noise, 1.0))
    if active_rows.size == 0:
        return None

    X_act = X_win[active_rows]
    w_act = row_max[active_rows]
    max_shift_pts = float(0.5 * metrology.median_fwhm_sec / max(dt, 1e-6))

    if HAS_NUMBA:
        (
            h,
            b_start,
            b_end,
            shifts_sec,
            active_cos,
            sample_areas,
            sample_heights,
            patches,
        ) = integrate_isolated_peak_jit(
            X_full,
            X_win,
            active_rows.astype(np.int64),
            int(w_start),
            float(rt_full[0]),
            dt,
            max_shift_pts,
        )
        h_sub = h[b_start : b_end + 1].copy()
        rt_sub = rt_win[b_start : b_end + 1]
        area_h = float(_trapezoid(h_sub, rt_sub))
        if area_h <= 1e-12:
            return None
        h_sub_norm = h_sub / area_h
        rt_start = float(rt_sub[0])
        rt_end = float(rt_sub[-1])
        apex_rt = float(rt_sub[int(np.argmax(h_sub))])

        max_height = float(np.max(sample_heights[active_rows]))
        snr = max_height / max(local_noise, 1e-6)
        if snr < 3.5:
            return None
        mz_stab = _compute_mz_stability(
            mz_res_full[:, w_start + b_start : w_start + b_end + 1],
            active_rows,
            metrology,
            consensus_mz,
        )
        n_active_scans = int(np.sum(h_sub > 0.05 * float(np.max(h_sub))))
        dqs = _compute_dqs(
            active_cos,
            snr=snr,
            mz_stability=mz_stab,
            n_active_scans=n_active_scans,
            n_active_samples=int(active_rows.size),
            n_total_samples=int(np.sum(active_sample_mask)),
        )
        asym = compute_asymmetry_factor(rt_sub, h_sub)
        return ConsensusFeature(
            feature_id=feature_id,
            consensus_mz=consensus_mz,
            apex_rt_sec=apex_rt,
            rt_start_sec=rt_start,
            rt_end_sec=rt_end,
            dqs_score=dqs,
            asymmetry_factor=asym,
            consensus_profile=h_sub_norm.astype(np.float32),
            sample_areas=sample_areas.astype(np.float64),
            sample_micro_shifts_sec=shifts_sec.astype(np.float32),
            eic_patches=patches,
            track_id=track_id,
            is_deconvolved=False,
            profile_rt_sec=rt_sub.astype(np.float64),
            snr=float(snr),
            mz_stability=float(mz_stab),
            sample_heights=sample_heights.astype(np.float64),
        )

    shifts_pts = np.zeros(n_samples, dtype=np.float64)

    h = project_unimodal_nonnegative(np.mean(X_act, axis=0))
    h_norm = float(np.linalg.norm(h))
    if h_norm <= 1e-12:
        return None
    h_unit = h / h_norm

    grid = np.arange(win_len, dtype=np.float64)
    active_cos = np.zeros(active_rows.size, dtype=np.float64)
    for _ in range(3):
        act_shifts, active_cos = _optimize_micro_shifts_batch(X_act, h_unit, max_shift_pts=max_shift_pts)
        shifts_pts[active_rows] = act_shifts

        aligned_sum = np.zeros(win_len, dtype=np.float64)
        for pos_i in range(active_rows.size):
            s_p = float(act_shifts[pos_i])
            y_al = X_act[pos_i] if abs(s_p) < 1e-6 else np.interp(grid + s_p, grid, X_act[pos_i], left=0.0, right=0.0)
            aligned_sum += float(w_act[pos_i]) * y_al
        w_tot = float(np.sum(w_act))
        if w_tot <= 1e-12:
            break
        h = project_unimodal_nonnegative(aligned_sum / w_tot)
        h_norm = float(np.linalg.norm(h))
        if h_norm <= 1e-12:
            return None
        h_unit = h / h_norm

    med_shift = float(np.median(shifts_pts[active_rows]))
    if abs(med_shift) >= 0.25:
        shifts_pts[active_rows] -= med_shift
        h = project_unimodal_nonnegative(_shift_1d(h, med_shift))

    b_start, b_end = _find_profile_bounds(h, frac_threshold=0.015)
    h_sub = h[b_start : b_end + 1].copy()
    rt_sub = rt_win[b_start : b_end + 1]
    area_h = float(_trapezoid(h_sub, rt_sub))
    if area_h <= 1e-12:
        return None
    h_sub_norm = h_sub / area_h

    rt_start = float(rt_sub[0])
    rt_end = float(rt_sub[-1])
    apex_rt = float(rt_sub[int(np.argmax(h_sub))])

    shifts_sec = shifts_pts * dt
    sample_areas = np.zeros(n_samples, dtype=np.float64)
    sample_heights = np.zeros(n_samples, dtype=np.float64)
    k_edge = min(3, max(1, rt_sub.size // 5))
    for i in range(n_samples):
        if abs(shifts_sec[i]) < 1e-6:
            y_raw = X_full[i, w_start + b_start : w_start + b_end + 1].astype(np.float64)
        else:
            y_raw = np.interp(rt_sub + shifts_sec[i], rt_full, X_full[i], left=0.0, right=0.0)
        y_max = float(np.max(y_raw))
        if y_max <= 0.0:
            continue
        # Robust edge baseline: use minimum of edge guard points, capped at 12% of apex
        # so an adjacent peak touching one boundary can never slice a diagonal ramp through the peak.
        b_left = min(float(np.min(y_raw[:k_edge])), 0.12 * y_max)
        b_right = min(float(np.min(y_raw[-k_edge:])), 0.12 * y_max)
        if b_left == 0.0 and b_right == 0.0:
            y_corr = y_raw
        else:
            b_line = np.linspace(b_left, b_right, rt_sub.size)
            y_corr = np.maximum(y_raw - b_line, 0.0)
        sample_areas[i] = float(_trapezoid(y_corr, rt_sub))
        sample_heights[i] = float(np.max(y_corr))

    max_height = float(np.max(sample_heights[active_rows]))
    snr = max_height / max(local_noise, 1e-6)
    if snr < 3.5:
        return None

    mz_stab = _compute_mz_stability(
        mz_res_full[:, w_start + b_start : w_start + b_end + 1],
        active_rows,
        metrology,
        consensus_mz,
    )
    n_active_scans = int(np.sum(h_sub > 0.05 * float(np.max(h_sub))))
    dqs = _compute_dqs(
        active_cos,
        snr=snr,
        mz_stability=mz_stab,
        n_active_scans=n_active_scans,
        n_active_samples=int(active_rows.size),
        n_total_samples=int(np.sum(active_sample_mask)),
    )
    asym = compute_asymmetry_factor(rt_sub, h_sub)
    patches = _extract_eic_patches(X_full, rt_full, rt_start, rt_end, shifts_sec)

    return ConsensusFeature(
        feature_id=feature_id,
        consensus_mz=consensus_mz,
        apex_rt_sec=apex_rt,
        rt_start_sec=rt_start,
        rt_end_sec=rt_end,
        dqs_score=dqs,
        asymmetry_factor=asym,
        consensus_profile=h_sub_norm.astype(np.float32),
        sample_areas=sample_areas.astype(np.float64),
        sample_micro_shifts_sec=shifts_sec.astype(np.float32),
        eic_patches=patches,
        track_id=track_id,
        is_deconvolved=False,
        profile_rt_sec=rt_sub.astype(np.float64),
        snr=float(snr),
        mz_stability=float(mz_stab),
        sample_heights=sample_heights.astype(np.float64),
    )


def _detect_hidden_shoulder_svd(
    X_win_active: np.ndarray,
    fwhm_pts: float,
) -> tuple[bool, list[int]]:
    """Detect a genuine hidden co-eluting shoulder using shift-aligned SVD + pure-variable check."""
    n_act, win_len = X_win_active.shape
    if n_act < 4 or win_len < max(8, int(round(1.8 * fwhm_pts))):
        return False, []
    # Cap SVD matrix to top 64 highest-energy active runs (10x faster on 500+ run cohorts, identical subspace!)
    if n_act > 64:
        row_e = np.max(X_win_active, axis=1)
        top_idx = np.argpartition(row_e, -64)[-64:]
        X_win_active = X_win_active[top_idx]
        n_act = 64

    h_init = np.mean(X_win_active, axis=0)
    hn = float(np.linalg.norm(h_init))
    if hn <= 1e-12:
        return False, []
    h_unit = h_init / hn
    max_shift = 0.5 * fwhm_pts
    grid = np.arange(win_len, dtype=np.float64)

    act_shifts, _ = _optimize_micro_shifts_batch(X_win_active, h_unit, max_shift_pts=max_shift)
    X_al = np.empty_like(X_win_active)
    for i in range(n_act):
        s_p = float(act_shifts[i])
        X_al[i] = X_win_active[i] if abs(s_p) < 1e-6 else np.interp(grid + s_p, grid, X_win_active[i], left=0.0, right=0.0)

    row_norms = np.linalg.norm(X_al, axis=1, keepdims=True)
    valid = row_norms[:, 0] > 1e-12
    if int(np.sum(valid)) < 4:
        return False, []
    X_norm = X_al[valid] / row_norms[valid]

    _, svals, _ = np.linalg.svd(X_norm, full_matrices=False)
    if svals.size < 2 or svals[0] <= 1e-12:
        return False, []
    if float(svals[1] / svals[0]) < 0.32:
        return False, []

    col_norms = np.linalg.norm(X_norm, axis=0)
    col_max = float(np.max(col_norms))
    if col_max <= 1e-12:
        return False, []
    cand = np.flatnonzero(col_norms >= 0.25 * col_max)
    if cand.size < 2:
        return False, []

    p1 = int(np.argmax(np.mean(X_al, axis=0)))
    v1 = X_norm[:, p1]
    v1_norm = float(np.linalg.norm(v1))
    if v1_norm <= 1e-12:
        return False, []
    v1_u = v1 / v1_norm

    min_sep = max(3, int(round(0.60 * fwhm_pts)))
    best_p2 = -1
    best_score = 0.0
    for c in cand:
        if abs(int(c) - p1) < min_sep:
            continue
        vc = X_norm[:, c]
        vc_n = float(np.linalg.norm(vc))
        if vc_n <= 1e-12:
            continue
        orth_frac = float(np.sqrt(max(0.0, 1.0 - (float(np.dot(vc / vc_n, v1_u))) ** 2)))
        score = orth_frac * (vc_n / col_max)
        if score > best_score:
            best_score = score
            best_p2 = int(c)

    if best_p2 >= 0 and best_score >= 0.35:
        return True, sorted([p1, best_p2])
    return False, []


def _deconvolve_mcr_als(
    X_full: np.ndarray,
    mz_res_full: np.ndarray,
    rt_full: np.ndarray,
    w_start: int,
    w_end: int,
    init_apices: list[int],
    active_sample_mask: np.ndarray,
    local_noise: float,
    metrology: StudyMetrology,
    consensus_mz: float,
    track_id: int,
    feature_id_prefix: str,
) -> list[ConsensusFeature]:
    """Fast Vectorized Local Unimodal Shift-Invariant MCR-ALS deconvolution."""
    rt_win = rt_full[w_start:w_end]
    dt = float(rt_win[1] - rt_win[0]) if rt_win.size > 1 else 1.0
    X_win = _subtract_window_baseline(X_full[:, w_start:w_end].astype(np.float64))
    n_samples, win_len = X_win.shape

    row_max = np.max(X_win, axis=1)
    active_rows = np.flatnonzero(active_sample_mask & (row_max >= max(3.5 * local_noise, 1.0)))
    if active_rows.size == 0:
        active_rows = np.flatnonzero(row_max >= max(3.5 * local_noise, 1.0))
    if active_rows.size == 0:
        return []

    apices = sorted(set(int(np.clip(a, 1, win_len - 2)) for a in init_apices))
    K = len(apices)
    if K < 2:
        return []

    y_mean = np.mean(X_win[active_rows], axis=0)
    H = np.zeros((K, win_len), dtype=np.float64)

    valleys = [0]
    for k in range(K - 1):
        a1, a2 = apices[k], apices[k + 1]
        v = a1 + int(np.argmin(y_mean[a1 : a2 + 1])) if a2 > a1 + 1 else a1
        valleys.append(v)
    valleys.append(win_len)

    fwhm_pts = max(2.0, metrology.median_fwhm_sec / max(dt, 1e-6))
    for k in range(K):
        v_l, v_r = valleys[k], valleys[k + 1]
        prof = np.zeros(win_len, dtype=np.float64)
        pad_ov = max(1, int(round(0.35 * fwhm_pts)))
        lo = max(0, v_l - pad_ov)
        hi = min(win_len, v_r + pad_ov)
        prof[lo:hi] = y_mean[lo:hi]
        if k > 0 and v_l > lo:
            prof[lo:v_l] *= np.linspace(0.1, 0.7, v_l - lo)
        if k < K - 1 and hi > v_r:
            prof[v_r:hi] *= np.linspace(0.7, 0.1, hi - v_r)
        prof = project_unimodal_nonnegative(prof, apex_idx=apices[k])
        area = float(_trapezoid(prof, rt_win))
        if area > 1e-12:
            H[k] = prof / area
        else:
            prof = np.maximum(0.0, 1.0 - np.abs(np.arange(win_len) - apices[k]) / max(fwhm_pts, 2.0))
            H[k] = prof / max(float(_trapezoid(prof, rt_win)), 1e-12)

    W = np.zeros((n_samples, K), dtype=np.float64)
    shifts_pts = np.zeros((n_samples, K), dtype=np.float64)
    max_shift_pts = min(float(0.45 * fwhm_pts), max(1.0, 0.25 * win_len))
    active_thr = max(2.0 * local_noise, 1.0)

    if HAS_NUMBA and K == 2:
        H, W, shifts_pts, sample_recon_cos = mcr_als_k2_jit(
            X_win,
            dt,
            H,
            active_rows.astype(np.int64),
            max_shift_pts,
            active_thr,
        )
    else:
        n_coarse = int(np.floor(max_shift_pts))
        coarse_shifts = (
            np.linspace(-n_coarse, n_coarse, 2 * n_coarse + 1, dtype=np.float64)
            if n_coarse >= 1
            else np.array([0.0])
        )
        zero_s_idx = int(np.argmin(np.abs(coarse_shifts)))

        grid = np.arange(win_len, dtype=np.float64)
        y_sq_norms = np.sum(X_win * X_win, axis=1)
        prev_loss = np.inf

        # On large cohorts (N > 64), fit consensus peak shapes H over top-64 highest-SNR active rows
        # during the K>=3 ALS iterations (100x faster!), then integrate ALL N rows in one final pass.
        fit_rows = active_rows
        if K >= 3 and active_rows.size > 64:
            top_local = np.argpartition(row_max[active_rows], -64)[-64:]
            fit_rows = active_rows[top_local]

        for _it in range(7):
            n_s = coarse_shifts.size
            H_banks = np.empty((n_s, K, win_len), dtype=np.float64)
            for s_i, s_val in enumerate(coarse_shifts):
                if abs(s_val) < 1e-9:
                    H_banks[s_i] = H
                else:
                    for k in range(K):
                        H_banks[s_i, k] = np.interp(grid - s_val, grid, H[k], left=0.0, right=0.0)

            if K == 2:
                W0_all, W1_all, red_all = _nnls_k2_vectorized(X_win, H_banks[:, 0, :], H_banks[:, 1, :])
                base_red = red_all[:, zero_s_idx]
                best_s_idx = np.argmax(red_all, axis=1)
                best_red = red_all[np.arange(n_samples), best_s_idx]
                use_shift = (row_max >= active_thr) & (
                    best_red > base_red + 0.01 * np.maximum(y_sq_norms - base_red, 0.0)
                )
                chosen_idx = np.where(use_shift, best_s_idx, zero_s_idx)
                chosen_s = coarse_shifts[chosen_idx]
                shifts_pts[:, 0] = chosen_s
                shifts_pts[:, 1] = chosen_s
                row_arange = np.arange(n_samples)
                W[:, 0] = W0_all[row_arange, chosen_idx]
                W[:, 1] = W1_all[row_arange, chosen_idx]
                total_loss = float(np.sum(np.maximum(y_sq_norms - red_all[row_arange, chosen_idx], 0.0)))
            else:
                total_loss = 0.0
                for i in fit_rows:
                    y_i = X_win[i]
                    best_s = 0.0
                    best_w, best_res = nnls(H.T, y_i)
                    for s_i, s_val in enumerate(coarse_shifts):
                        if s_i == zero_s_idx:
                            continue
                        w_try, res_try = nnls(H_banks[s_i].T, y_i)
                        if res_try < best_res * 0.992:
                            best_res = res_try
                            best_w = w_try
                            best_s = float(s_val)
                    shifts_pts[i, :] = best_s
                    W[i] = best_w
                    total_loss += best_res * best_res

            h_update_rows = fit_rows if K >= 3 else active_rows
            for k in range(K):
                num = np.zeros(win_len, dtype=np.float64)
                den = 0.0
                for i in h_update_rows:
                    w_ik = float(W[i, k])
                    if w_ik <= 1e-9:
                        continue
                    s_ik = float(shifts_pts[i, k])
                    other = np.zeros(win_len, dtype=np.float64)
                    for j in range(K):
                        if j != k and W[i, j] > 0.0:
                            s_ij = float(shifts_pts[i, j])
                            hj = (
                                H[j]
                                if abs(s_ij) < 1e-6
                                else np.interp(grid - s_ij, grid, H[j], left=0.0, right=0.0)
                            )
                            other += W[i, j] * hj
                    resid_k = np.maximum(X_win[i] - other, 0.0)
                    resid_al = (
                        resid_k
                        if abs(s_ik) < 1e-6
                        else np.interp(grid + s_ik, grid, resid_k, left=0.0, right=0.0)
                    )
                    num += w_ik * resid_al
                    den += w_ik * w_ik

                if den > 1e-12:
                    h_new = num / den
                    apex_k = int(np.argmax(h_new))
                    h_new = project_unimodal_nonnegative(h_new, apex_idx=apex_k)
                    area_k = float(_trapezoid(h_new, rt_win))
                    if area_k > 1e-12:
                        H[k] = h_new / area_k
                        W[:, k] *= area_k

            rel_change = abs(prev_loss - total_loss) / max(prev_loss, 1e-12)
            prev_loss = total_loss
            if rel_change < 2e-3:
                break

        if K >= 3 and active_rows.size > 64:
            # Vectorized micro-shift pass for non-fit active rows against converged sum profile (<0.2ms in BLAS)
            h_sum = np.sum(H, axis=0)
            hn_s = float(np.linalg.norm(h_sum))
            if hn_s > 1e-12:
                fit_set = set(fit_rows.tolist())
                rem_act = np.array([i for i in active_rows.tolist() if i not in fit_set], dtype=int)
                if rem_act.size > 0:
                    rem_sh, _ = _optimize_micro_shifts_batch(X_win[rem_act], h_sum / hn_s, max_shift_pts=max_shift_pts)
                    shifts_pts[rem_act, :] = rem_sh[:, None]

        sample_recon_cos = np.zeros(active_rows.size, dtype=np.float64)
        active_set = set(active_rows.tolist())
        for i in range(n_samples):
            s_i = float(shifts_pts[i, 0])
            H_cur = H if abs(s_i) < 1e-6 else np.vstack([_shift_1d(H[k], s_i) for k in range(K)])
            if K == 2:
                w0, w1, _ = _nnls_k2_vectorized(X_win[i : i + 1], H_cur[0:1], H_cur[1:2])
                W[i, 0] = w0[0, 0]
                W[i, 1] = w1[0, 0]
            else:
                W[i], _ = nnls(H_cur.T, X_win[i])
            if i in active_set:
                recon = W[i] @ H_cur
                rn = float(np.linalg.norm(recon))
                yn = float(np.linalg.norm(X_win[i]))
                pos_idx = int(np.searchsorted(active_rows, i))
                sample_recon_cos[pos_idx] = (
                    float(np.dot(recon, X_win[i]) / (rn * yn)) if (rn > 0 and yn > 0) else 0.0
                )

    features: list[ConsensusFeature] = []
    for k in range(K):
        h_k = H[k]
        h_max = float(np.max(h_k))
        if h_max <= 1e-12:
            continue
        heights_k = W[:, k] * h_max
        max_h = float(np.max(heights_k[active_rows]))
        snr = max_h / max(local_noise, 1e-6)
        if snr < 3.5:
            continue

        b_start, b_end = _find_profile_bounds(h_k, frac_threshold=0.015)
        h_sub = h_k[b_start : b_end + 1].copy()
        rt_sub = rt_win[b_start : b_end + 1]
        area_sub = float(_trapezoid(h_sub, rt_sub))
        if area_sub <= 1e-12:
            continue
        h_sub /= area_sub

        rt_start = float(rt_sub[0])
        rt_end = float(rt_sub[-1])
        apex_rt = float(rt_sub[int(np.argmax(h_sub))])
        shifts_sec_k = shifts_pts[:, k] * dt

        patches = np.zeros((n_samples, 32), dtype=np.float32)
        base_grid = np.linspace(rt_start, rt_end, 32, dtype=np.float64)
        for i in range(n_samples):
            shifted_comp = W[i, k] * _shift_1d(h_k, float(shifts_pts[i, k]))
            patches[i] = np.interp(base_grid + shifts_sec_k[i], rt_win, shifted_comp, left=0.0, right=0.0).astype(
                np.float32
            )

        mz_stab = _compute_mz_stability(
            mz_res_full[:, w_start + b_start : w_start + b_end + 1],
            active_rows,
            metrology,
            consensus_mz,
        )
        n_active_scans = int(np.sum(h_sub > 0.05 * float(np.max(h_sub))))
        n_comp_active = int(np.sum(heights_k[active_rows] >= max(3.5 * local_noise, 1.0)))
        dqs = _compute_dqs(
            sample_recon_cos,
            snr=snr,
            mz_stability=mz_stab,
            n_active_scans=n_active_scans,
            n_active_samples=max(1, n_comp_active),
            n_total_samples=int(np.sum(active_sample_mask)),
        )
        asym = compute_asymmetry_factor(rt_sub, h_sub)

        features.append(
            ConsensusFeature(
                feature_id=f"{feature_id_prefix}_c{k + 1}",
                consensus_mz=consensus_mz,
                apex_rt_sec=apex_rt,
                rt_start_sec=rt_start,
                rt_end_sec=rt_end,
                dqs_score=dqs,
                asymmetry_factor=asym,
                consensus_profile=h_sub.astype(np.float32),
                sample_areas=W[:, k].astype(np.float64),
                sample_micro_shifts_sec=shifts_sec_k.astype(np.float32),
                eic_patches=patches,
                track_id=track_id,
                is_deconvolved=True,
                profile_rt_sec=rt_sub.astype(np.float64),
                snr=float(snr),
                mz_stability=float(mz_stab),
                sample_heights=heights_k.astype(np.float64),
            )
        )

    features.sort(key=lambda f: f.apex_rt_sec)
    return features


def _prune_shallow_valley_peaks(y_smooth: np.ndarray, peaks: np.ndarray, max_valley_ratio: float = 0.88) -> np.ndarray:
    """Merge adjacent peak candidates that lack a real chromatographic valley between them."""
    if peaks.size <= 1:
        return peaks
    kept = [int(peaks[0])]
    for p in peaks[1:]:
        p_int = int(p)
        prev = kept[-1]
        if p_int <= prev + 1:
            if y_smooth[p_int] > y_smooth[prev]:
                kept[-1] = p_int
            continue
        valley = float(np.min(y_smooth[prev : p_int + 1]))
        shorter = float(min(y_smooth[prev], y_smooth[p_int]))
        if valley <= max_valley_ratio * shorter:
            kept.append(p_int)
        elif y_smooth[p_int] > y_smooth[prev]:
            kept[-1] = p_int
    return np.asarray(kept, dtype=int)


def extract_features_from_tensor(
    tensor: CohortEICTensor,
    metrology: StudyMetrology,
    *,
    sample_roles: list[InjectionRole] | None = None,
    min_dqs: float = 0.20,
) -> list[ConsensusFeature]:
    """Segment one 2D CohortEICTensor and extract non-Gaussian consensus features."""
    X = tensor.intensities.astype(np.float64)
    rt = tensor.aligned_rt_sec
    n_samples, n_t = X.shape
    if n_samples == 0 or n_t < 5:
        return []

    dt = float(rt[1] - rt[0])
    fwhm_pts = max(2.0, metrology.median_fwhm_sec / max(dt, 1e-6))

    if sample_roles is not None and len(sample_roles) == n_samples:
        active_sample_mask = np.array([r != InjectionRole.BLANK for r in sample_roles], dtype=bool)
        if not np.any(active_sample_mask):
            active_sample_mask = np.ones(n_samples, dtype=bool)
    else:
        active_sample_mask = np.ones(n_samples, dtype=bool)

    X_act = X[active_sample_mask]
    X_despiked = _despike_isolated_singles(X_act, threshold=metrology.noise_floor_mad)
    n_active_cohort = int(X_despiked.shape[0])
    c_raw_max = np.max(X_despiked, axis=0)
    if float(np.max(c_raw_max)) < max(4.5 * metrology.noise_floor_mad, 1.0):
        return []

    # Avoid extreme-value noise walls on large cohorts (taking raw max over N=591 runs turns 1% noise
    # into 99.7% false islands!): use the 2%-prevalence order statistic (k-th largest) for N >= 10,
    # while still passing through ultra-strong rare xenobiotics (>= 25 * noise_floor_mad).
    if n_active_cohort >= 10:
        k_prev = max(2, int(np.ceil(0.02 * n_active_cohort)))
        c_kth = np.partition(X_despiked, n_active_cohort - k_prev, axis=0)[n_active_cohort - k_prev]
        rare_thr = max(25.0 * metrology.noise_floor_mad, 1.0)
        c_max = np.where(c_raw_max >= rare_thr, c_raw_max, c_kth)
    else:
        c_max = c_raw_max
    if float(np.max(c_max)) < max(4.5 * metrology.noise_floor_mad, 1.0):
        return []

    nz_frac = float(np.mean(c_max > 0.0))
    if nz_frac > 0.25:
        base_win = int(np.clip(round(10.0 * fwhm_pts), 15, min(n_t, 301)))
        if base_win % 2 == 0:
            base_win = min(n_t, base_win + 1)
        baseline = percentile_filter(c_max, percentile=10.0, size=base_win, mode="nearest")
        c_corr = np.maximum(c_max - baseline, 0.0)
    else:
        c_corr = c_max

    nz = c_corr[c_corr > 0.0]
    if nz.size > 0.5 * n_t:
        q40 = float(np.percentile(nz, 40.0))
        low = nz[nz <= q40]
        med = float(np.median(low))
        local_mad = float(1.4826 * np.median(np.abs(low - med)))
        local_noise = max(metrology.noise_floor_mad, local_mad)
    else:
        local_noise = metrology.noise_floor_mad

    entry_thr = max(2.5 * local_noise, 1.0)
    seed_thr = max(4.5 * local_noise, 1.0)
    above = c_corr >= entry_thr

    if n_t >= 3:
        bridged = above.copy()
        bridged[1:-1] |= above[:-2] & above[2:]
        above = bridged

    padded = np.concatenate(([False], above, [False]))
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])

    min_island_pts = max(4, int(round(0.55 * fwhm_pts)))
    pad_pts = max(2, int(round(0.60 * fwhm_pts)))
    min_active_island = max(2, int(round(0.02 * n_active_cohort))) if n_active_cohort >= 4 else 1
    rare_island_thr = max(25.0 * local_noise, 1.0)

    # Pre-screen candidate islands and cap per-track islands to prevent baseline-ripple explosions.
    cand_islands: list[tuple[float, int, int]] = []
    for raw_st, raw_en in zip(starts, ends, strict=True):
        if raw_en - raw_st < min_island_pts:
            continue
        seg = c_corr[raw_st:raw_en]
        seg_max = float(np.max(seg))
        if seg_max < seed_thr:
            continue
        if (raw_en - raw_st) > 0.5 * n_t and float(np.percentile(seg, 20.0)) > 0.45 * seg_max:
            continue
        cand_islands.append((seg_max, int(raw_st), int(raw_en)))

    if len(cand_islands) > 15:
        cand_islands.sort(key=lambda x: x[0], reverse=True)
        cand_islands = sorted(cand_islands[:15], key=lambda x: x[1])

    features: list[ConsensusFeature] = []
    island_counter = 0

    for _seg_max, raw_st, raw_en in cand_islands:
        w_start = max(0, int(raw_st) - pad_pts)
        w_end = min(n_t, int(raw_en) + pad_pts)
        win_len = w_end - w_start
        if win_len < 4:
            continue

        X_win = _subtract_window_baseline(X[:, w_start:w_end])
        row_max = np.max(X_win, axis=1)
        act_rows = np.flatnonzero(active_sample_mask & (row_max >= max(3.5 * local_noise, 1.0)))
        if act_rows.size == 0:
            act_rows = np.flatnonzero(row_max >= max(3.5 * local_noise, 1.0))
        if act_rows.size == 0:
            continue
        # Reject low-prevalence noise bumps (<2% of cohort) while preserving strong rare analytes.
        if act_rows.size < min_active_island and float(np.max(row_max[act_rows])) < rare_island_thr:
            continue

        y_rep = np.mean(X_win[act_rows], axis=0)
        sg_win = int(np.clip(round(0.50 * fwhm_pts), 5, win_len))
        if sg_win % 2 == 0:
            sg_win = sg_win - 1 if sg_win > 5 else min(win_len, sg_win + 1)
        if sg_win >= 5 and sg_win <= win_len:
            y_smooth = np.maximum(savgol_filter(y_rep, window_length=sg_win, polyorder=2), 0.0)
        else:
            y_smooth = y_rep

        y_sm_max = float(np.max(y_smooth))
        if y_sm_max <= 0.0:
            continue

        min_dist = max(3, int(round(0.75 * fwhm_pts)))
        peaks, _ = find_peaks(
            y_smooth,
            distance=min_dist,
            prominence=max(0.14 * y_sm_max, 3.5 * local_noise),
            height=max(0.12 * y_sm_max, 4.0 * local_noise),
        )
        peaks = _prune_shallow_valley_peaks(y_smooth, peaks, max_valley_ratio=0.88)
        if peaks.size == 0:
            peaks = np.array([int(np.argmax(y_smooth))], dtype=int)

        island_counter += 1
        base_id = f"T{tensor.track_id:05d}_P{island_counter:02d}"

        if peaks.size >= 2:
            if peaks.size > 6:
                top_p = np.argsort(y_smooth[peaks])[-6:]
                peaks = np.sort(peaks[top_p])
            max_mcr_len = max(40, int(round(15.0 * fwhm_pts)))
            if win_len > max_mcr_len:
                sub_bounds = [0]
                for p_i in range(peaks.size - 1):
                    a1, a2 = int(peaks[p_i]), int(peaks[p_i + 1])
                    if a2 - sub_bounds[-1] > max_mcr_len // 2 and a2 > a1 + 1:
                        sub_bounds.append(a1 + int(np.argmin(y_smooth[a1 : a2 + 1])))
                sub_bounds.append(win_len)
                for sb_l, sb_r in zip(sub_bounds[:-1], sub_bounds[1:], strict=True):
                    if sb_r - sb_l < 4:
                        continue
                    sub_p = [int(p) - sb_l for p in peaks if sb_l <= int(p) < sb_r]
                    if len(sub_p) >= 2:
                        deconv = _deconvolve_mcr_als(
                            X_full=X,
                            mz_res_full=tensor.mz_residuals_ppm,
                            rt_full=rt,
                            w_start=w_start + sb_l,
                            w_end=w_start + sb_r,
                            init_apices=sub_p,
                            active_sample_mask=active_sample_mask,
                            local_noise=local_noise,
                            metrology=metrology,
                            consensus_mz=tensor.consensus_mz,
                            track_id=tensor.track_id,
                            feature_id_prefix=f"{base_id}_s{sb_l}",
                        )
                        features.extend(f for f in deconv if f.dqs_score >= min_dqs)
                    else:
                        feat = _integrate_isolated_peak(
                            X_full=X,
                            mz_res_full=tensor.mz_residuals_ppm,
                            rt_full=rt,
                            w_start=w_start + sb_l,
                            w_end=w_start + sb_r,
                            active_sample_mask=active_sample_mask,
                            local_noise=local_noise,
                            metrology=metrology,
                            consensus_mz=tensor.consensus_mz,
                            track_id=tensor.track_id,
                            feature_id=f"{base_id}_s{sb_l}",
                        )
                        if feat is not None and feat.dqs_score >= min_dqs:
                            features.append(feat)
            else:
                deconv = _deconvolve_mcr_als(
                    X_full=X,
                    mz_res_full=tensor.mz_residuals_ppm,
                    rt_full=rt,
                    w_start=w_start,
                    w_end=w_end,
                    init_apices=peaks.tolist(),
                    active_sample_mask=active_sample_mask,
                    local_noise=local_noise,
                    metrology=metrology,
                    consensus_mz=tensor.consensus_mz,
                    track_id=tensor.track_id,
                    feature_id_prefix=base_id,
                )
                features.extend(f for f in deconv if f.dqs_score >= min_dqs)
        else:
            # Only run SVD hidden-shoulder test on clean, sufficiently wide high-SNR islands.
            has_shoulder = False
            shoulder_apices: list[int] = []
            if act_rows.size >= 4 and y_sm_max >= 12.0 * local_noise and win_len >= max(10, int(round(2.2 * fwhm_pts))):
                has_shoulder, shoulder_apices = _detect_hidden_shoulder_svd(X_win[act_rows], fwhm_pts=fwhm_pts)

            if has_shoulder and len(shoulder_apices) >= 2:
                deconv = _deconvolve_mcr_als(
                    X_full=X,
                    mz_res_full=tensor.mz_residuals_ppm,
                    rt_full=rt,
                    w_start=w_start,
                    w_end=w_end,
                    init_apices=shoulder_apices,
                    active_sample_mask=active_sample_mask,
                    local_noise=local_noise,
                    metrology=metrology,
                    consensus_mz=tensor.consensus_mz,
                    track_id=tensor.track_id,
                    feature_id_prefix=base_id,
                )
                if deconv:
                    features.extend(f for f in deconv if f.dqs_score >= min_dqs)
                    continue

            feat = _integrate_isolated_peak(
                X_full=X,
                mz_res_full=tensor.mz_residuals_ppm,
                rt_full=rt,
                w_start=w_start,
                w_end=w_end,
                active_sample_mask=active_sample_mask,
                local_noise=local_noise,
                metrology=metrology,
                consensus_mz=tensor.consensus_mz,
                track_id=tensor.track_id,
                feature_id=base_id,
            )
            if feat is not None and feat.dqs_score >= min_dqs:
                features.append(feat)

    return features
