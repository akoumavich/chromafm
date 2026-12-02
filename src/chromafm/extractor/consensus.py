"""Non-Gaussian consensus peak segmentation & shift-aware multi-sample integration.

Implements:
  - Non-parametric cohort EIC island segmentation (no Gaussian peak assumptions).
  - Rank-1 bounded micro-shift consensus integration against shared non-parametric profile h(t).
  - Local Unimodal Shift-Invariant MCR-ALS / NMF deconvolution for co-eluting/overlapping peaks.
  - Analytical Data Quality Score (DQS), USP asymmetry factor, and 32-pt EIC patches for Phase 2.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import percentile_filter
from scipy.optimize import nnls
from scipy.signal import find_peaks, savgol_filter

from chromafm.corpus.schema import InjectionRole
from chromafm.extractor.massgrid import CohortEICTensor
from chromafm.extractor.metrology import StudyMetrology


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
    # Store blocks as (sum_val, count)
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
    arr = np.maximum(np.asarray(y, dtype=np.float64), 0.0)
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
    """Compute USP chromatographic asymmetry factor A_s = b / a at 10% peak height.

    A_s > 1 indicates tailing (e.g. HILIC), A_s < 1 fronting, A_s == 1 symmetric.
    """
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
    n, length = X_win.shape
    if length < 3:
        return np.maximum(X_win, 0.0)
    k_edge = min(2, length // 4) or 1
    b_left = np.min(X_win[:, :k_edge], axis=1, keepdims=True)
    b_right = np.min(X_win[:, -k_edge:], axis=1, keepdims=True)
    alpha = np.linspace(0.0, 1.0, length, dtype=np.float64)[None, :]
    baseline = b_left * (1.0 - alpha) + b_right * alpha
    return np.maximum(X_win - baseline, 0.0)


def _despike_isolated_singles(X: np.ndarray, threshold: float) -> np.ndarray:
    """Zero out isolated 1-scan electronic spikes (neighbors both <= threshold) without clipping peaks."""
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
) -> float:
    """Compute bounded Data Quality Score in [0, 1] combining shape coherence, SNR, m/z stability, coverage."""
    coherence = float(np.median(cos_sims)) if cos_sims.size > 0 else 0.0
    coherence = float(np.clip(coherence, 0.0, 1.0))

    # Map SNR smoothly via logistic curve on log10(SNR): SNR=3 -> ~0.35, SNR=10 -> ~0.73, SNR=50 -> ~0.95
    log_snr = np.log10(max(snr, 1e-3))
    snr_score = float(1.0 / (1.0 + np.exp(-2.2 * (log_snr - 0.6))))

    scan_score = float(np.clip((n_active_scans - 2.0) / 6.0, 0.0, 1.0))
    mz_score = float(np.clip(mz_stability, 0.0, 1.0))

    dqs = 0.40 * coherence + 0.25 * snr_score + 0.20 * mz_score + 0.15 * scan_score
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
    # Include one boundary anchor point where signal reaches baseline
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
        # Subtract endpoint linear baseline for clean shape tokenization.
        b = np.linspace(y[0], y[-1], n_patch_pts)
        patches[i] = np.maximum(y - b, 0.0).astype(np.float32)
    return patches


def _optimize_micro_shift(
    y: np.ndarray,
    h_unit: np.ndarray,
    max_shift_pts: float,
    step: float = 0.5,
) -> tuple[float, float]:
    """Find bounded shift delta in [-max_shift_pts, +max_shift_pts] maximizing cosine(y(t+delta), h(t))."""
    y_norm = float(np.linalg.norm(y))
    if y_norm <= 1e-12:
        return 0.0, 0.0

    base_cos = float(np.dot(y, h_unit) / y_norm)
    if max_shift_pts < step:
        return 0.0, base_cos

    n_steps = int(np.floor(max_shift_pts / step))
    shifts = np.linspace(-n_steps * step, n_steps * step, 2 * n_steps + 1)
    grid = np.arange(y.size, dtype=np.float64)

    best_shift = 0.0
    best_cos = base_cos
    for s in shifts:
        if abs(s) < 1e-9:
            continue
        # Sample y at grid + s so if sample peak is delayed by +s, y(t + s) aligns with h(t).
        y_aligned = np.interp(grid + s, grid, y, left=0.0, right=0.0)
        yn = float(np.linalg.norm(y_aligned))
        if yn <= 1e-12:
            continue
        c = float(np.dot(y_aligned, h_unit) / yn)
        if c > best_cos + 0.003:
            best_cos = c
            best_shift = float(s)
    return best_shift, best_cos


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
    """Rank-1 bounded micro-shift consensus integration for an isolated (arbitrary-shape) peak."""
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

    max_shift_pts = float(0.5 * metrology.median_fwhm_sec / max(dt, 1e-6))
    shifts_pts = np.zeros(n_samples, dtype=np.float64)

    # Initialize consensus profile as weighted mean of active traces.
    h = np.mean(X_win[active_rows], axis=0)
    h = project_unimodal_nonnegative(h)
    h_norm = float(np.linalg.norm(h))
    if h_norm <= 1e-12:
        return None
    h_unit = h / h_norm

    # Alternating micro-shift alignment + non-parametric unimodal consensus profile estimation.
    grid = np.arange(win_len, dtype=np.float64)
    active_cos = np.zeros(active_rows.size, dtype=np.float64)
    for _ in range(3):
        aligned_sum = np.zeros(win_len, dtype=np.float64)
        weight_sum = 0.0
        for idx_pos, i in enumerate(active_rows):
            s_pts, cos_val = _optimize_micro_shift(X_win[i], h_unit, max_shift_pts=max_shift_pts)
            shifts_pts[i] = s_pts
            active_cos[idx_pos] = cos_val
            y_al = np.interp(grid + s_pts, grid, X_win[i], left=0.0, right=0.0)
            w = float(row_max[i])
            aligned_sum += w * y_al
            weight_sum += w
        if weight_sum <= 1e-12:
            break
        h = project_unimodal_nonnegative(aligned_sum / weight_sum)
        h_norm = float(np.linalg.norm(h))
        if h_norm <= 1e-12:
            return None
        h_unit = h / h_norm

    # Center shifts so median shift across active samples is ~0 (avoids drifting consensus RT).
    med_shift = float(np.median(shifts_pts[active_rows]))
    if abs(med_shift) >= 0.25:
        shifts_pts[active_rows] -= med_shift
        h = project_unimodal_nonnegative(_shift_1d(h, med_shift))

    # Determine tight consensus integration boundaries on h(t).
    b_start, b_end = _find_profile_bounds(h, frac_threshold=0.015)
    h_sub = h[b_start : b_end + 1].copy()
    rt_sub = rt_win[b_start : b_end + 1]
    area_h = float(np.trapezoid(h_sub, rt_sub))
    if area_h <= 1e-12:
        return None
    h_sub_norm = h_sub / area_h

    rt_start = float(rt_sub[0])
    rt_end = float(rt_sub[-1])
    apex_local = int(np.argmax(h_sub))
    apex_rt = float(rt_sub[apex_local])

    # Consensus integration across ALL samples using identical shifted window [rt_start + delta_i, rt_end + delta_i].
    shifts_sec = shifts_pts * dt
    sample_areas = np.zeros(n_samples, dtype=np.float64)
    sample_heights = np.zeros(n_samples, dtype=np.float64)
    for i in range(n_samples):
        shifted_rt = rt_sub + shifts_sec[i]
        y_raw = np.interp(shifted_rt, rt_full, X_full[i], left=0.0, right=0.0)
        b_line = np.linspace(float(y_raw[0]), float(y_raw[-1]), rt_sub.size)
        y_corr = np.maximum(y_raw - b_line, 0.0)
        sample_areas[i] = float(np.trapezoid(y_corr, rt_sub))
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
    dqs = _compute_dqs(active_cos, snr=snr, mz_stability=mz_stab, n_active_scans=n_active_scans)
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
    """Detect a hidden co-eluting shoulder using shift-aligned SVD + pure-variable separation."""
    n_act, win_len = X_win_active.shape
    if n_act < 3 or win_len < max(7, int(round(1.5 * fwhm_pts))):
        return False, []

    # First align each active row by its optimal single micro-shift so RT jitter doesn't inflate rank!
    h_init = np.mean(X_win_active, axis=0)
    hn = float(np.linalg.norm(h_init))
    if hn <= 1e-12:
        return False, []
    h_unit = h_init / hn
    max_shift = 0.5 * fwhm_pts
    grid = np.arange(win_len, dtype=np.float64)

    X_al = np.empty_like(X_win_active)
    for i in range(n_act):
        s_pts, _ = _optimize_micro_shift(X_win_active[i], h_unit, max_shift_pts=max_shift)
        X_al[i] = np.interp(grid + s_pts, grid, X_win_active[i], left=0.0, right=0.0)

    # Row-normalize active traces so high-intensity samples don't mask concentration ratio differences.
    row_norms = np.linalg.norm(X_al, axis=1, keepdims=True)
    valid = (row_norms[:, 0] > 1e-12)
    if int(np.sum(valid)) < 3:
        return False, []
    X_norm = X_al[valid] / row_norms[valid]

    _, svals, vh = np.linalg.svd(X_norm, full_matrices=False)
    if svals.size < 2 or svals[0] <= 1e-12:
        return False, []
    ratio = float(svals[1] / svals[0])
    if ratio < 0.25:
        return False, []

    # Pure-variable (SIMPLISMA-style) check: find two time points with most orthogonal sample vectors.
    col_norms = np.linalg.norm(X_norm, axis=0)
    col_max = float(np.max(col_norms))
    if col_max <= 1e-12:
        return False, []
    cand = np.flatnonzero(col_norms >= 0.20 * col_max)
    if cand.size < 2:
        return False, []

    # First pure variable: apex of mean trace
    p1 = int(np.argmax(np.mean(X_al, axis=0)))
    v1 = X_norm[:, p1]
    v1_norm = float(np.linalg.norm(v1))
    if v1_norm <= 1e-12:
        return False, []
    v1_u = v1 / v1_norm

    min_sep = max(3, int(round(0.55 * fwhm_pts)))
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

    # Require genuine orthogonal variance at a distinct elution time (not a subtle derivative ripple).
    if best_p2 >= 0 and best_score >= 0.30:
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
    """Local Unimodal Shift-Invariant MCR-ALS deconvolution for overlapping / co-eluting peaks."""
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

    # Non-parametric initialization: partition at deepest valleys between consecutive apices.
    valleys = [0]
    for k in range(K - 1):
        a1, a2 = apices[k], apices[k + 1]
        if a2 > a1 + 1:
            v = a1 + int(np.argmin(y_mean[a1 : a2 + 1]))
        else:
            v = a1
        valleys.append(v)
    valleys.append(win_len)

    fwhm_pts = max(2.0, metrology.median_fwhm_sec / max(dt, 1e-6))
    for k in range(K):
        v_l, v_r = valleys[k], valleys[k + 1]
        prof = np.zeros(win_len, dtype=np.float64)
        # Allow smooth overlap across the valley so MCR-ALS can resolve shared tails cleanly.
        pad_ov = max(1, int(round(0.35 * fwhm_pts)))
        lo = max(0, v_l - pad_ov)
        hi = min(win_len, v_r + pad_ov)
        prof[lo:hi] = y_mean[lo:hi]
        # Taper outside own valley to avoid initial duplicate collapse.
        if k > 0 and v_l > lo:
            prof[lo:v_l] *= np.linspace(0.1, 0.7, v_l - lo)
        if k < K - 1 and hi > v_r:
            prof[v_r:hi] *= np.linspace(0.7, 0.1, hi - v_r)
        prof = project_unimodal_nonnegative(prof, apex_idx=apices[k])
        area = float(np.trapezoid(prof, rt_win))
        if area > 1e-12:
            H[k] = prof / area
        else:
            # Minimal non-zero triangular seed around apex (never Gaussian!).
            prof = np.maximum(0.0, 1.0 - np.abs(np.arange(win_len) - apices[k]) / max(fwhm_pts, 2.0))
            H[k] = prof / max(float(np.trapezoid(prof, rt_win)), 1e-12)

    W = np.zeros((n_samples, K), dtype=np.float64)
    shifts_pts = np.zeros((n_samples, K), dtype=np.float64)
    max_shift_pts = min(float(0.45 * fwhm_pts), max(1.0, 0.25 * win_len))
    coarse_shifts = np.arange(
        -int(np.floor(max_shift_pts)),
        int(np.floor(max_shift_pts)) + 1,
        1.0,
        dtype=np.float64,
    )
    if coarse_shifts.size == 0:
        coarse_shifts = np.array([0.0])

    grid = np.arange(win_len, dtype=np.float64)
    prev_loss = np.inf

    for _it in range(10):
        # Step 1: W-step + bounded micro-shift optimization per sample.
        total_loss = 0.0
        for i in range(n_samples):
            y_i = X_win[i]
            if float(np.max(y_i)) < max(2.0 * local_noise, 1.0):
                shifts_pts[i, :] = 0.0
                w_i, res = nnls(H.T, y_i)
                W[i] = w_i
                continue

            best_s = 0.0
            best_w, best_res = nnls(H.T, y_i)
            for s in coarse_shifts:
                if abs(s) < 1e-9:
                    continue
                H_s = np.vstack([_shift_1d(H[k], s) for k in range(K)])
                w_try, res_try = nnls(H_s.T, y_i)
                if res_try < best_res * 0.992:
                    best_res = res_try
                    best_w = w_try
                    best_s = float(s)

            # Fine per-component +-0.5 grid point micro-shift refinement around best_s.
            cur_shifts = np.full(K, best_s, dtype=np.float64)
            H_cur = np.vstack([_shift_1d(H[k], cur_shifts[k]) for k in range(K)])
            for k in range(K):
                for delta in (-0.5, 0.5):
                    cand_s = float(np.clip(cur_shifts[k] + delta, -max_shift_pts, max_shift_pts))
                    if abs(cand_s - cur_shifts[k]) < 1e-6:
                        continue
                    H_try = H_cur.copy()
                    H_try[k] = _shift_1d(H[k], cand_s)
                    w_try, res_try = nnls(H_try.T, y_i)
                    if res_try < best_res * 0.995:
                        best_res = res_try
                        best_w = w_try
                        cur_shifts[k] = cand_s
                        H_cur = H_try

            shifts_pts[i] = cur_shifts
            W[i] = best_w
            total_loss += best_res * best_res

        # Step 2: H-step (shift-aligned unimodal consensus profile update for each component).
        for k in range(K):
            num = np.zeros(win_len, dtype=np.float64)
            den = 0.0
            for i in active_rows:
                w_ik = float(W[i, k])
                if w_ik <= 1e-9:
                    continue
                # Residual attributed to component k in sample i's frame.
                other = np.zeros(win_len, dtype=np.float64)
                for j in range(K):
                    if j != k and W[i, j] > 0.0:
                        other += W[i, j] * _shift_1d(H[j], shifts_pts[i, j])
                resid_k = np.maximum(X_win[i] - other, 0.0)
                # Shift residual back to consensus frame.
                resid_al = np.interp(grid + shifts_pts[i, k], grid, resid_k, left=0.0, right=0.0)
                num += w_ik * resid_al
                den += w_ik * w_ik

            if den > 1e-12:
                h_new = num / den
                # Keep apex anchored near component's own region so components don't swap identities.
                apex_k = int(np.argmax(h_new))
                h_new = project_unimodal_nonnegative(h_new, apex_idx=apex_k)
                area_k = float(np.trapezoid(h_new, rt_win))
                if area_k > 1e-12:
                    H[k] = h_new / area_k
                    W[:, k] *= area_k

        rel_change = abs(prev_loss - total_loss) / max(prev_loss, 1e-12)
        prev_loss = total_loss
        if rel_change < 1e-3:
            break

    # Final exact W pass with converged normalized H (so integral(H[k]) == 1 => W[:, k] == exact area).
    sample_recon_cos = np.zeros(active_rows.size, dtype=np.float64)
    for idx_pos, i in enumerate(active_rows):
        H_cur = np.vstack([_shift_1d(H[k], shifts_pts[i, k]) for k in range(K)])
        W[i], _ = nnls(H_cur.T, X_win[i])
        recon = W[i] @ H_cur
        rn = float(np.linalg.norm(recon))
        yn = float(np.linalg.norm(X_win[i]))
        sample_recon_cos[idx_pos] = float(np.dot(recon, X_win[i]) / (rn * yn)) if (rn > 0 and yn > 0) else 0.0

    for i in range(n_samples):
        if i not in active_rows:
            H_cur = np.vstack([_shift_1d(H[k], shifts_pts[i, k]) for k in range(K)])
            W[i], _ = nnls(H_cur.T, X_win[i])

    # Package each valid deconvolved component into a ConsensusFeature.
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
        area_sub = float(np.trapezoid(h_sub, rt_sub))
        if area_sub <= 1e-12:
            continue
        h_sub /= area_sub

        rt_start = float(rt_sub[0])
        rt_end = float(rt_sub[-1])
        apex_rt = float(rt_sub[int(np.argmax(h_sub))])
        shifts_sec_k = shifts_pts[:, k] * dt

        # Deconvolved 32-pt EIC patches for Phase 2 (component contribution + proportional residual).
        patches = np.zeros((n_samples, 32), dtype=np.float32)
        base_grid = np.linspace(rt_start, rt_end, 32, dtype=np.float64)
        for i in range(n_samples):
            shifted_comp = W[i, k] * _shift_1d(h_k, shifts_pts[i, k])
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
        dqs = _compute_dqs(sample_recon_cos, snr=snr, mz_stability=mz_stab, n_active_scans=n_active_scans)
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
    # Suppress isolated 1-scan electronic spikes before cohort summary detection.
    X_despiked = _despike_isolated_singles(X_act, threshold=metrology.noise_floor_mad)
    c_max = np.max(X_despiked, axis=0)
    if float(np.max(c_max)) < max(4.5 * metrology.noise_floor_mad, 1.0):
        return []

    # Non-parametric rolling lower-percentile baseline (skip expensive filter on sparse tracks).
    nz_frac = float(np.mean(c_max > 0.0))
    if nz_frac > 0.25:
        base_win = int(np.clip(round(10.0 * fwhm_pts), 15, min(n_t, 301)))
        if base_win % 2 == 0:
            base_win = min(n_t, base_win + 1)
        baseline = percentile_filter(c_max, percentile=10.0, size=base_win, mode="nearest")
        c_corr = np.maximum(c_max - baseline, 0.0)
    else:
        c_corr = c_max

    # Local noise estimation on this mass track.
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

    # Bridge single-scan micro-dropouts inside a peak.
    if n_t >= 3:
        bridged = above.copy()
        bridged[1:-1] |= above[:-2] & above[2:]
        above = bridged

    # Extract contiguous chromatographic islands.
    padded = np.concatenate(([False], above, [False]))
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])

    min_island_pts = max(3, int(round(0.30 * fwhm_pts)))
    pad_pts = max(2, int(round(0.60 * fwhm_pts)))
    features: list[ConsensusFeature] = []
    island_counter = 0

    for raw_st, raw_en in zip(starts, ends, strict=True):
        if raw_en - raw_st < min_island_pts:
            continue
        seg = c_corr[raw_st:raw_en]
        seg_max = float(np.max(seg))
        if seg_max < seed_thr:
            continue
        # Reject flat persistent solvent/column-bleed traces spanning > 50% of gradient.
        if (raw_en - raw_st) > 0.5 * n_t and float(np.percentile(seg, 20.0)) > 0.45 * seg_max:
            continue

        w_start = max(0, int(raw_st) - pad_pts)
        w_end = min(n_t, int(raw_en) + pad_pts)
        win_len = w_end - w_start
        if win_len < 4:
            continue

        # Representative active trace inside this island for apex / shoulder discovery.
        X_win = _subtract_window_baseline(X[:, w_start:w_end])
        row_max = np.max(X_win, axis=1)
        act_rows = np.flatnonzero(active_sample_mask & (row_max >= max(3.5 * local_noise, 1.0)))
        if act_rows.size == 0:
            act_rows = np.flatnonzero(row_max >= max(3.5 * local_noise, 1.0))
        if act_rows.size == 0:
            continue

        y_rep = np.mean(X_win[act_rows], axis=0)
        # Savitzky-Golay smoothing (preserves peak asymmetry & shoulders, unlike Gaussian smoothing).
        sg_win = int(np.clip(round(0.45 * fwhm_pts), 5, win_len))
        if sg_win % 2 == 0:
            sg_win = sg_win - 1 if sg_win > 5 else min(win_len, sg_win + 1)
        if sg_win >= 5 and sg_win <= win_len:
            y_smooth = np.maximum(savgol_filter(y_rep, window_length=sg_win, polyorder=2), 0.0)
        else:
            y_smooth = y_rep

        y_sm_max = float(np.max(y_smooth))
        if y_sm_max <= 0.0:
            continue

        min_dist = max(3, int(round(0.65 * fwhm_pts)))
        peaks, _ = find_peaks(
            y_smooth,
            distance=min_dist,
            prominence=max(0.08 * y_sm_max, 3.0 * local_noise),
            height=max(0.10 * y_sm_max, 3.5 * local_noise),
        )
        if peaks.size == 0:
            peaks = np.array([int(np.argmax(y_smooth))], dtype=int)

        island_counter += 1
        base_id = f"T{tensor.track_id:05d}_P{island_counter:02d}"

        if peaks.size >= 2:
            # Cap at top 6 most prominent apices in any single crowded window.
            if peaks.size > 6:
                top_p = np.argsort(y_smooth[peaks])[-6:]
                peaks = np.sort(peaks[top_p])
            # Guard MCR-ALS against extremely wide solvent-bleed islands (> 15 FWHM) by splitting at deep valleys.
            max_mcr_len = max(40, int(round(15.0 * fwhm_pts)))
            if win_len > max_mcr_len:
                sub_bounds = [0]
                for p_i in range(peaks.size - 1):
                    a1, a2 = int(peaks[p_i]), int(peaks[p_i + 1])
                    if a2 - sub_bounds[-1] > max_mcr_len // 2 and a2 > a1 + 1:
                        v_idx = a1 + int(np.argmin(y_smooth[a1 : a2 + 1]))
                        sub_bounds.append(v_idx)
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
            # Check for hidden co-eluting shoulder with differing cross-sample concentration ratios.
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
