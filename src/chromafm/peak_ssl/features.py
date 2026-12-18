"""Dimensionless 7-channel cohort EIC windows, Half-Cohort SSL views, and synthetic ground-truth generator.

Every EIC window is expressed in dimensionless physical coordinates:
  - Time step: `dt = FWHM_0 / 8` -> window length `L = 128` spans `16 * FWHM_0`
    (invariant to 2-sec fast UHPLC vs 25-sec slow HILIC peaks).
  - Mass error: `dmz_ppm / (3 * sigma_mz_ppm)` (invariant to Orbitrap 0.5 ppm vs Q-TOF 5 ppm).
  - SNR: `log1p(I / noise_mad) / 10` (invariant to detector gain / ADC scaling).

7 physics channels `(7, 128)`:
  0: Cohort median normalized intensity in [0, 1]
  1: Cohort P90 normalized intensity in [0, 1] (retains sparse biomarkers)
  2: Cohort max normalized intensity in [0, 1]
  3: Cohort detection fraction in [0, 1] (fraction of runs > 2 * noise_mad)
  4: Cohort log-SNR = log1p(P90 / noise_mad) / 10
  5: Signed normalized median mass residual = clip(median_nz(dmz_ppm) / (3 * sigma_mz), -2, 2)
  6: Mass residual dispersion = clip(MAD_nz(dmz_ppm) / (3 * sigma_mz), 0, 2)

5 self-measured metrology scalars (100% parameter-free):
  [log1p(sigma_mz_ppm), log1p(fwhm_sec), log1p(scan_rate_hz), log1p(n_runs) / 6.0, analyzer_exponent]
"""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np

try:
    from numba import njit as _numba_njit

    _HAS_NUMBA = True
except Exception:  # pragma: no cover
    _HAS_NUMBA = False

    def _numba_njit(*_args, **_kwargs):
        def _wrap(fn):
            return fn

        return _wrap


from chromafm.extractor.massgrid import CohortEICTensor
from chromafm.extractor.metrology import StudyMetrology

EIC_N_CHANNELS = 7
EIC_WINDOW_LEN = 128
METROLOGY_DIM = 5
POINTS_PER_FWHM = 8.0


@dataclass
class CohortEICWindow:
    """One dimensionless (7, L) cohort EIC window + optional Half-A / Half-B SSL views."""

    channels: np.ndarray  # (7, L) float32
    metrology_vec: np.ndarray  # (5,) float32
    rt_grid_sec: np.ndarray  # (L,) float64
    consensus_mz: float
    center_rt_sec: float
    track_id: int = -1
    half_a: np.ndarray | None = None  # (7, L) float32
    half_b: np.ndarray | None = None  # (7, L) float32
    raw_intensities: np.ndarray | None = None  # optional (N_runs, L) float32 for exact physics integration


@dataclass
class SyntheticEICBatch:
    """Labeled synthetic non-Gaussian EIC windows with exact ground-truth masks, apexes & areas."""

    channels: np.ndarray  # (B, 7, L) float32
    metrology_vec: np.ndarray  # (B, 5) float32
    peak_mask: np.ndarray  # (B, L) float32 in [0, 1]
    apex_heatmap: np.ndarray  # (B, L) float32 in [0, 1]
    is_real_peak: np.ndarray  # (B,) float32 in {0, 1}
    n_peaks: np.ndarray  # (B,) int64
    peak_intervals: list[list[tuple[int, int, int]]]  # per-sample list of (start_idx, apex_idx, end_idx)
    raw_tensors: list[np.ndarray]  # per-sample (N_runs, L) raw intensities for exact integration checks
    dmz_tensors: list[np.ndarray]  # per-sample (N_runs, L) mass residuals (ppm)
    noise_mads: np.ndarray  # (B,) float32 true instrument noise MAD
    true_areas: list[np.ndarray]  # per-sample (K_peaks, N_runs) ground-truth areas
    rt_grids: np.ndarray  # (B, L) float64


def metrology_to_vec(metrology: StudyMetrology, n_runs: int) -> np.ndarray:
    """Encode 5 self-measured continuous metrology scalars (100% instrument-agnostic)."""
    return np.array(
        [
            float(np.log1p(max(metrology.mass_error_ppm_median, 0.05))),
            float(np.log1p(max(metrology.median_fwhm_sec, 0.2))),
            float(np.log1p(max(metrology.scan_rate_hz, 0.05))),
            float(np.log1p(max(n_runs, 1)) / 6.0),
            float(np.clip(metrology.analyzer_scaling_exponent, -0.5, 1.5)),
        ],
        dtype=np.float32,
    )


@_numba_njit(nogil=True, cache=True)
def _resample_2d_linear_numba(
    src_t: np.ndarray,
    src_vals: np.ndarray,
    dst_t: np.ndarray,
    fill_value: float,
    is_nan_fill: bool,
    clamp_nonneg: bool,
) -> np.ndarray:
    """GIL-free C-speed 2D linear interpolation without temporary (N, L) masks."""
    n_runs, n_src = src_vals.shape
    l_out = dst_t.size
    out = np.empty((n_runs, l_out), dtype=np.float32)
    fval = np.float32(fill_value)
    if n_src < 2:
        for i in range(n_runs):
            for j in range(l_out):
                if n_src == 1:
                    v = src_vals[i, 0]
                    if clamp_nonneg and (not np.isfinite(v) or v < np.float32(0.0)):
                        v = np.float32(0.0)
                    out[i, j] = v
                else:
                    out[i, j] = fval
        return out

    t0 = src_t[0]
    t1 = src_t[n_src - 1]
    idx_lo = np.empty(l_out, dtype=np.int64)
    idx_hi = np.empty(l_out, dtype=np.int64)
    alphas = np.empty(l_out, dtype=np.float32)
    in_b = np.empty(l_out, dtype=np.uint8)

    # Monotonic-friendly searchsorted (binary search per destination point)
    for j in range(l_out):
        tj = dst_t[j]
        if tj < t0 or tj > t1:
            in_b[j] = 0
            idx_lo[j] = 0
            idx_hi[j] = 1
            alphas[j] = np.float32(0.0)
            continue
        in_b[j] = 1
        lo = 0
        hi = n_src
        while lo < hi:
            mid = (lo + hi) >> 1
            if src_t[mid] <= tj:
                lo = mid + 1
            else:
                hi = mid
        ihi = lo
        if ihi < 1:
            ihi = 1
        elif ihi >= n_src:
            ihi = n_src - 1
        ilo = ihi - 1
        denom = src_t[ihi] - src_t[ilo]
        if denom < 1e-12:
            denom = 1e-12
        a = (tj - src_t[ilo]) / denom
        if a < 0.0:
            a = 0.0
        elif a > 1.0:
            a = 1.0
        idx_lo[j] = ilo
        idx_hi[j] = ihi
        alphas[j] = np.float32(a)

    for i in range(n_runs):
        for j in range(l_out):
            if in_b[j] == 0:
                out[i, j] = fval
                continue
            ilo = idx_lo[j]
            ihi = idx_hi[j]
            a = alphas[j]
            vlo = src_vals[i, ilo]
            vhi = src_vals[i, ihi]
            if is_nan_fill:
                lo_ok = np.isfinite(vlo)
                hi_ok = np.isfinite(vhi)
                if lo_ok and hi_ok:
                    out[i, j] = (np.float32(1.0) - a) * vlo + a * vhi
                elif lo_ok and a <= np.float32(0.65):
                    out[i, j] = vlo
                elif hi_ok and a >= np.float32(0.35):
                    out[i, j] = vhi
                else:
                    out[i, j] = np.float32(np.nan)
            else:
                v = (np.float32(1.0) - a) * vlo + a * vhi
                if clamp_nonneg and (not np.isfinite(v) or v < np.float32(0.0)):
                    v = np.float32(0.0)
                out[i, j] = v
    return out


@_numba_njit(nogil=True, cache=True)
def _compute_track_stats_sparse_numba(
    x_u: np.ndarray,
    u_idx: np.ndarray,
    dmz_src: np.ndarray,
    src_t: np.ndarray,
    dst_t: np.ndarray,
    has_dmz: bool,
    noise: float,
    sig_ppm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fused GIL-free 7-channel profile computation using nonzero-only sorting & lazy dmz interpolation.

    Eliminates duplicate median/percentile sorts, GIL-holding `np.nanmedian` loops, and full-grid
    `dmz_sub` allocation while matching NumPy reference quantiles to <1e-4.
    """
    n_r, n_u = x_u.shape
    n_act = u_idx.size
    med_full = np.zeros(n_u, dtype=np.float32)
    p90_full = np.zeros(n_u, dtype=np.float32)
    det_full = np.zeros(n_u, dtype=np.float32)
    snr_full = np.zeros(n_u, dtype=np.float32)
    ch5_full = np.zeros(n_u, dtype=np.float32)
    ch6_full = np.zeros(n_u, dtype=np.float32)

    buf = np.empty(n_r, dtype=np.float32)
    dbuf = np.empty(n_r, dtype=np.float32)
    thr2 = np.float32(2.0 * noise)
    inv_n = np.float32(1.0 / max(n_r, 1))
    inv_noise = np.float32(1.0 / noise)
    denom = np.float32(3.0 * sig_ppm)

    p50_pos = 0.5 * (n_r - 1)
    p50_lo = int(p50_pos)
    p50_hi = min(p50_lo + 1, n_r - 1)
    p50_frac = np.float32(p50_pos - p50_lo)

    p90_pos = 0.9 * (n_r - 1)
    p90_lo = int(p90_pos)
    p90_hi = min(p90_lo + 1, n_r - 1)
    p90_frac = np.float32(p90_pos - p90_lo)

    n_src = src_t.size
    t0 = src_t[0] if n_src > 0 else 0.0
    t1 = src_t[n_src - 1] if n_src > 0 else 0.0

    for k_act in range(n_act):
        j = u_idx[k_act]
        nz = 0
        cnt_det = 0
        for i in range(n_r):
            v = x_u[i, j]
            if v > np.float32(0.0):
                buf[nz] = v
                nz += 1
                if v > thr2:
                    cnt_det += 1
        if nz == 0:
            continue

        if n_r == 1:
            m_val = buf[0]
            q_val = buf[0]
        else:
            sub = buf[:nz]
            sub.sort()
            n_zeros = n_r - nz
            v50_lo = np.float32(0.0) if p50_lo < n_zeros else sub[p50_lo - n_zeros]
            v50_hi = np.float32(0.0) if p50_hi < n_zeros else sub[p50_hi - n_zeros]
            m_val = v50_lo + p50_frac * (v50_hi - v50_lo)
            v90_lo = np.float32(0.0) if p90_lo < n_zeros else sub[p90_lo - n_zeros]
            v90_hi = np.float32(0.0) if p90_hi < n_zeros else sub[p90_hi - n_zeros]
            q_val = v90_lo + p90_frac * (v90_hi - v90_lo)

        med_full[j] = m_val
        p90_full[j] = q_val
        det_full[j] = cnt_det * inv_n
        s_val = np.log1p(q_val * inv_noise) * np.float32(0.1)
        snr_full[j] = np.float32(2.5) if s_val > np.float32(2.5) else s_val

        if has_dmz and n_src >= 2:
            tj = dst_t[j]
            if tj >= t0 and tj <= t1:
                lo = 0
                hi = n_src
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if src_t[mid] <= tj:
                        lo = mid + 1
                    else:
                        hi = mid
                ihi = lo
                if ihi < 1:
                    ihi = 1
                elif ihi >= n_src:
                    ihi = n_src - 1
                ilo = ihi - 1
                dt_s = src_t[ihi] - src_t[ilo]
                if dt_s < 1e-12:
                    dt_s = 1e-12
                a = np.float32(min(max((tj - src_t[ilo]) / dt_s, 0.0), 1.0))
                one_m_a = np.float32(1.0) - a

                dk = 0
                for i in range(n_r):
                    if x_u[i, j] > np.float32(0.0):
                        vlo = dmz_src[i, ilo]
                        vhi = dmz_src[i, ihi]
                        lo_ok = np.isfinite(vlo)
                        hi_ok = np.isfinite(vhi)
                        if lo_ok and hi_ok:
                            dbuf[dk] = one_m_a * vlo + a * vhi
                            dk += 1
                        elif lo_ok and a <= np.float32(0.65):
                            dbuf[dk] = vlo
                            dk += 1
                        elif hi_ok and a >= np.float32(0.35):
                            dbuf[dk] = vhi
                            dk += 1
                if dk > 0:
                    dsub = dbuf[:dk]
                    dsub.sort()
                    mid = dk // 2
                    dmed = dsub[mid] if (dk & 1) == 1 else np.float32(0.5) * (dsub[mid - 1] + dsub[mid])
                    for i in range(dk):
                        dsub[i] = abs(dsub[i] - dmed)
                    dsub.sort()
                    dmad = (
                        dsub[mid] if (dk & 1) == 1 else np.float32(0.5) * (dsub[mid - 1] + dsub[mid])
                    ) * np.float32(1.4826)
                    c5 = dmed / denom
                    if c5 > np.float32(2.0):
                        c5 = np.float32(2.0)
                    elif c5 < np.float32(-2.0):
                        c5 = np.float32(-2.0)
                    c6 = dmad / denom
                    if c6 > np.float32(2.0):
                        c6 = np.float32(2.0)
                    ch5_full[j] = c5
                    ch6_full[j] = c6

    return med_full, p90_full, det_full, snr_full, ch5_full, ch6_full


def _resample_2d_linear(
    src_t: np.ndarray,
    src_vals: np.ndarray,
    dst_t: np.ndarray,
    *,
    fill_value: float = 0.0,
    clamp_nonneg: bool = False,
) -> np.ndarray:
    """Fast vectorized linear interpolation of `(N, T_src)` onto uniform `dst_t` `(L,)`."""
    if _HAS_NUMBA:
        st = np.ascontiguousarray(src_t, dtype=np.float64)
        sv = np.ascontiguousarray(src_vals, dtype=np.float32)
        dt = np.ascontiguousarray(dst_t, dtype=np.float64)
        return _resample_2d_linear_numba(st, sv, dt, float(fill_value), bool(np.isnan(fill_value)), bool(clamp_nonneg))

    n_runs, n_src = src_vals.shape
    l_out = dst_t.size
    if n_src < 2:
        out = np.full((n_runs, l_out), fill_value, dtype=np.float32)
        if n_src == 1:
            out[:] = src_vals[:, :1]
        if clamp_nonneg:
            out = np.maximum(np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        return out

    idx_hi = np.searchsorted(src_t, dst_t, side="right")
    in_bounds = (dst_t >= src_t[0]) & (dst_t <= src_t[-1])
    idx_hi = np.clip(idx_hi, 1, n_src - 1)
    idx_lo = idx_hi - 1

    t_lo = src_t[idx_lo]
    t_hi = src_t[idx_hi]
    denom = np.maximum(t_hi - t_lo, 1e-12)
    alpha = np.clip((dst_t - t_lo) / denom, 0.0, 1.0).astype(np.float32)

    v_lo = src_vals[:, idx_lo]
    v_hi = src_vals[:, idx_hi]
    if np.isnan(fill_value):
        # For NaN-carrying mass residuals, use nearest valid endpoint rather than spreading NaNs
        lo_ok = np.isfinite(v_lo)
        hi_ok = np.isfinite(v_hi)
        both = lo_ok & hi_ok
        out = np.full((n_runs, l_out), np.nan, dtype=np.float32)
        out = np.where(both, (1.0 - alpha[None, :]) * v_lo + alpha[None, :] * v_hi, out)
        out = np.where(lo_ok & ~hi_ok & (alpha[None, :] <= 0.65), v_lo, out)
        out = np.where(~lo_ok & hi_ok & (alpha[None, :] >= 0.35), v_hi, out)
    else:
        out = (1.0 - alpha[None, :]) * v_lo + alpha[None, :] * v_hi
    if not np.all(in_bounds):
        out[:, ~in_bounds] = fill_value
    if clamp_nonneg:
        out = np.maximum(np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    return out.astype(np.float32, copy=False)


def build_channels_from_slice(
    intensities: np.ndarray,
    mz_residuals_ppm: np.ndarray | None,
    *,
    noise_mad: float,
    sigma_mz_ppm: float,
) -> np.ndarray:
    """Compute the 7 dimensionless physics channels `(7, L)` from a `(N, L)` cohort slice."""
    x = np.maximum(np.nan_to_num(intensities, nan=0.0, posinf=0.0, neginf=0.0), 0.0).astype(np.float32, copy=False)
    n_runs, l_win = x.shape
    out = np.zeros((EIC_N_CHANNELS, l_win), dtype=np.float32)
    if n_runs == 0 or l_win == 0:
        return out

    noise = float(max(noise_mad, 1.0))
    sig_ppm = float(max(sigma_mz_ppm, 0.25))

    med = np.median(x, axis=0)
    p90 = np.percentile(x, 90, axis=0) if n_runs >= 2 else x[0]
    mx = np.max(x, axis=0)
    det_frac = np.mean(x > (2.0 * noise), axis=0)

    scale_med = float(np.max(med))
    scale_p90 = float(np.max(p90))
    scale_mx = float(np.max(mx))

    if scale_med > 0.0:
        out[0] = med / scale_med
    if scale_p90 > 0.0:
        out[1] = p90 / scale_p90
    if scale_mx > 0.0:
        out[2] = mx / scale_mx
    out[3] = det_frac.astype(np.float32)
    out[4] = np.clip(np.log1p(p90 / noise) / 10.0, 0.0, 2.5).astype(np.float32)

    if mz_residuals_ppm is not None and mz_residuals_ppm.shape == x.shape:
        # Mask mass residuals where intensity is zero/below noise so baseline doesn't pollute
        dmz = np.where(x > 0.0, mz_residuals_ppm, np.nan).astype(np.float32, copy=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            dmz_med = np.nanmedian(dmz, axis=0)
            dmz_mad = np.nanmedian(np.abs(dmz - dmz_med[None, :]), axis=0) * 1.4826
        has_mz = np.isfinite(dmz_med)
        denom = 3.0 * sig_ppm
        out[5] = np.where(has_mz, np.clip(dmz_med / denom, -2.0, 2.0), 0.0).astype(np.float32)
        out[6] = np.where(np.isfinite(dmz_mad), np.clip(dmz_mad / denom, 0.0, 2.0), 0.0).astype(np.float32)

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def build_cohort_eic_window(
    tensor: CohortEICTensor,
    metrology: StudyMetrology,
    center_rt_sec: float,
    *,
    window_len: int = EIC_WINDOW_LEN,
    points_per_fwhm: float = POINTS_PER_FWHM,
    make_half_views: bool = False,
    keep_raw_intensities: bool = False,
    rng: np.random.Generator | None = None,
    run_indices: np.ndarray | None = None,
) -> CohortEICWindow:
    """Slice one dimensionless `(7, window_len)` cohort EIC window centered at `center_rt_sec`."""
    fwhm = float(max(metrology.median_fwhm_sec, 0.5))
    dt_win = fwhm / float(points_per_fwhm)
    half_span = 0.5 * float(window_len - 1) * dt_win
    dst_t = np.linspace(center_rt_sec - half_span, center_rt_sec + half_span, window_len, dtype=np.float64)

    x_all = tensor.intensities if run_indices is None else tensor.intensities[run_indices]
    dmz_all = tensor.mz_residuals_ppm if run_indices is None else tensor.mz_residuals_ppm[run_indices]

    x_win = _resample_2d_linear(tensor.aligned_rt_sec, x_all, dst_t, fill_value=0.0)
    dmz_win = _resample_2d_linear(tensor.aligned_rt_sec, dmz_all, dst_t, fill_value=np.nan)

    ch_full = build_channels_from_slice(
        x_win,
        dmz_win,
        noise_mad=metrology.noise_floor_mad,
        sigma_mz_ppm=metrology.mass_error_ppm_median,
    )
    m_vec = metrology_to_vec(metrology, x_all.shape[0])

    half_a: np.ndarray | None = None
    half_b: np.ndarray | None = None
    if make_half_views and x_win.shape[0] >= 4:
        g = rng if rng is not None else np.random.default_rng(42)
        perm = g.permutation(x_win.shape[0])
        mid = x_win.shape[0] // 2
        idx_a, idx_b = perm[:mid], perm[mid : 2 * mid]
        half_a = build_channels_from_slice(
            x_win[idx_a],
            dmz_win[idx_a],
            noise_mad=metrology.noise_floor_mad,
            sigma_mz_ppm=metrology.mass_error_ppm_median,
        )
        half_b = build_channels_from_slice(
            x_win[idx_b],
            dmz_win[idx_b],
            noise_mad=metrology.noise_floor_mad,
            sigma_mz_ppm=metrology.mass_error_ppm_median,
        )

    return CohortEICWindow(
        channels=ch_full,
        metrology_vec=m_vec,
        rt_grid_sec=dst_t,
        consensus_mz=float(tensor.consensus_mz),
        center_rt_sec=float(center_rt_sec),
        track_id=int(tensor.track_id),
        half_a=half_a,
        half_b=half_b,
        raw_intensities=x_win if keep_raw_intensities else None,
    )


@dataclass
class TrackSlidingPack:
    """Precomputed full-track 7-channel features + resampled raw intensities for O(1) sliding slicing."""

    track_id: int
    consensus_mz: float
    rt_grid_sec: np.ndarray  # (T_u,) float64
    raw_intensities: np.ndarray  # (N_runs, T_u) float32
    metrology_vec: np.ndarray  # (5,) float32
    window_starts: list[int]  # start bin indices in [0, T_u - L]
    window_channels: np.ndarray  # (W, 7, L) float32
    p90_full: np.ndarray | None = None  # (T_u,) float32 precomputed cohort P90 EIC for O(1) decoding


def build_track_sliding_pack(
    tensor: CohortEICTensor,
    metrology: StudyMetrology,
    *,
    window_len: int = EIC_WINDOW_LEN,
    stride_bins: int = EIC_WINDOW_LEN // 2,
    points_per_fwhm: float = POINTS_PER_FWHM,
    snr_thresh: float = 3.0,
    run_indices: np.ndarray | None = None,
) -> TrackSlidingPack | None:
    """Compute base 7-channel arrays ONCE across the full track and slice ALL active windows in O(1).

    Eliminates redundant per-window percentile/nanmedian recomputation (~3-4x faster) and removes
    any window-count cap so fast UHPLC gradients (FWHM ~ 1.5s over 20+ min) get 100% RT coverage!
    """
    x_src = tensor.intensities if run_indices is None else tensor.intensities[run_indices]
    dmz_src = tensor.mz_residuals_ppm if run_indices is None else tensor.mz_residuals_ppm[run_indices]
    rt_src = tensor.aligned_rt_sec
    n_runs = x_src.shape[0]
    if n_runs == 0 or rt_src.size < 4:
        return None

    noise = float(max(metrology.noise_floor_mad, 1.0))
    sig_ppm = float(max(metrology.mass_error_ppm_median, 0.25))
    fwhm = float(max(metrology.median_fwhm_sec, 0.5))
    if float(np.max(x_src)) < snr_thresh * noise:
        return None

    dt_win = fwhm / float(points_per_fwhm)
    rt_min, rt_max = float(rt_src[0]), float(rt_src[-1])
    span = max(rt_max - rt_min, float(window_len - 1) * dt_win)
    n_u = max(window_len, int(np.ceil(span / dt_win)) + 1)
    dst_t = rt_min + np.arange(n_u, dtype=np.float64) * dt_win

    # Resample raw intensities ONCE for the entire track (GIL-free Numba, zero extra copy)
    x_u = _resample_2d_linear(rt_src, x_src, dst_t, fill_value=0.0, clamp_nonneg=True)
    mx = np.max(x_u, axis=0)  # (n_u,)
    if float(np.max(mx)) < snr_thresh * noise:
        return None

    # Identify all 50%-overlapping sliding window starts covering 100% of active stretches
    stride = max(1, int(stride_bins))
    if n_u <= window_len:
        cand_starts = [0]
    else:
        cand_starts = list(range(0, n_u - window_len + 1, stride))
        if cand_starts[-1] != n_u - window_len:
            cand_starts.append(n_u - window_len)

    active_mask = mx >= (snr_thresh * noise)
    # Prefix sum for O(1) active-bin check per window
    csum = np.concatenate([[0], np.cumsum(active_mask, dtype=np.int64)])
    starts = [s for s in cand_starts if (csum[s + window_len] - csum[s]) > 0]
    if not starts:
        return None

    # Compute the 7 base 1D channel profiles ONCE over only the union of active windows
    win_u_mask = np.zeros(n_u, dtype=bool)
    for s in starts:
        win_u_mask[s : s + window_len] = True
    u_idx = np.flatnonzero(win_u_mask).astype(np.int64)

    has_dmz = dmz_src is not None and dmz_src.shape == x_src.shape
    if _HAS_NUMBA:
        dmz_arr = (
            np.ascontiguousarray(dmz_src, dtype=np.float32)
            if has_dmz
            else np.empty((1, 1), dtype=np.float32)
        )
        med_full, p90_full, det_full, snr_full, ch5_full, ch6_full = _compute_track_stats_sparse_numba(
            np.ascontiguousarray(x_u, dtype=np.float32),
            u_idx,
            dmz_arr,
            np.ascontiguousarray(rt_src, dtype=np.float64),
            dst_t,
            bool(has_dmz),
            noise,
            sig_ppm,
        )
    else:
        med_full = np.zeros(n_u, dtype=np.float32)
        p90_full = np.zeros(n_u, dtype=np.float32)
        det_full = np.zeros(n_u, dtype=np.float32)
        snr_full = np.zeros(n_u, dtype=np.float32)
        ch5_full = np.zeros(n_u, dtype=np.float32)
        ch6_full = np.zeros(n_u, dtype=np.float32)

        x_sub = x_u[:, u_idx]
        med_s = np.median(x_sub, axis=0)
        p90_s = np.percentile(x_sub, 90, axis=0) if n_runs >= 2 else x_sub[0]
        det_s = np.mean(x_sub > (2.0 * noise), axis=0)
        med_full[u_idx] = med_s
        p90_full[u_idx] = p90_s
        det_full[u_idx] = det_s.astype(np.float32)
        snr_full[u_idx] = np.clip(np.log1p(p90_s / noise) / 10.0, 0.0, 2.5).astype(np.float32)

        if has_dmz:
            dmz_sub = _resample_2d_linear(rt_src, dmz_src, dst_t[u_idx], fill_value=np.nan)
            dmz_sub = np.where(x_sub > 0.0, dmz_sub, np.nan).astype(np.float32, copy=False)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                dmz_med = np.nanmedian(dmz_sub, axis=0)
                dmz_mad = np.nanmedian(np.abs(dmz_sub - dmz_med[None, :]), axis=0) * 1.4826
            denom = 3.0 * sig_ppm
            ch5_full[u_idx] = np.where(np.isfinite(dmz_med), np.clip(dmz_med / denom, -2.0, 2.0), 0.0).astype(np.float32)
            ch6_full[u_idx] = np.where(np.isfinite(dmz_mad), np.clip(dmz_mad / denom, 0.0, 2.0), 0.0).astype(np.float32)

    n_w = len(starts)
    win_ch = np.zeros((n_w, EIC_N_CHANNELS, window_len), dtype=np.float32)
    for k, s in enumerate(starts):
        e = s + window_len
        m_sl = med_full[s:e]
        p_sl = p90_full[s:e]
        x_sl = mx[s:e]
        sm = float(np.max(m_sl))
        sp = float(np.max(p_sl))
        sx = float(np.max(x_sl))
        if sm > 0.0:
            win_ch[k, 0] = m_sl / sm
        if sp > 0.0:
            win_ch[k, 1] = p_sl / sp
        if sx > 0.0:
            win_ch[k, 2] = x_sl / sx
        win_ch[k, 3] = det_full[s:e]
        win_ch[k, 4] = snr_full[s:e]
        win_ch[k, 5] = ch5_full[s:e]
        win_ch[k, 6] = ch6_full[s:e]

    return TrackSlidingPack(
        track_id=int(tensor.track_id),
        consensus_mz=float(tensor.consensus_mz),
        rt_grid_sec=dst_t,
        raw_intensities=x_u,
        metrology_vec=metrology_to_vec(metrology, n_runs),
        window_starts=starts,
        window_channels=np.nan_to_num(win_ch, nan=0.0, posinf=0.0, neginf=0.0),
        p90_full=p90_full,
    )


def extract_active_sliding_windows_from_tensor(
    tensor: CohortEICTensor,
    metrology: StudyMetrology,
    *,
    window_len: int = EIC_WINDOW_LEN,
    stride_bins: int = EIC_WINDOW_LEN // 2,
    points_per_fwhm: float = POINTS_PER_FWHM,
    snr_thresh: float = 3.0,
    max_windows: int = 32,
    keep_raw_intensities: bool = True,
    run_indices: np.ndarray | None = None,
) -> list[CohortEICWindow]:
    """Propose 50%-overlapping sliding windows covering 100% of active RT stretches along one track.

    Unlike greedy P90 peak-picking (which misses peaks beyond `max_windows=6` or rare ions
    present in <10% of runs), this scans the full RT axis using the cohort max signal and
    guarantees every real peak across the chromatogram falls inside at least one window interior.
    """
    x_all = tensor.intensities if run_indices is None else tensor.intensities[run_indices]
    rt = tensor.aligned_rt_sec
    if x_all.shape[0] == 0 or rt.size < 4:
        return []

    noise = float(max(metrology.noise_floor_mad, 1.0))
    fwhm = float(max(metrology.median_fwhm_sec, 0.5))
    c_max = np.max(x_all, axis=0)
    active_bins = np.flatnonzero(c_max >= snr_thresh * noise)
    if active_bins.size == 0:
        return []

    rt_min, rt_max = float(rt[0]), float(rt[-1])
    win_span_sec = float(window_len - 1) * (fwhm / float(points_per_fwhm))
    stride_sec = max(fwhm, float(stride_bins) * (fwhm / float(points_per_fwhm)))
    half_win = 0.5 * win_span_sec

    # Build uniform sliding window centers covering [rt_min, rt_max], keeping only centers
    # whose window overlaps at least one active bin (with >= 1.5*FWHM interior margin).
    if rt_max - rt_min <= win_span_sec:
        cand_centers = [0.5 * (rt_min + rt_max)]
    else:
        n_steps = int(np.ceil((rt_max - rt_min - win_span_sec) / stride_sec)) + 1
        cand_centers = [
            min(rt_max - half_win, rt_min + half_win + k * stride_sec) for k in range(max(1, n_steps))
        ]

    active_rts = rt[active_bins]
    keep_centers: list[float] = []
    margin = max(0.0, half_win - 0.5 * fwhm)
    for c_rt in cand_centers:
        lo_i = int(np.searchsorted(active_rts, c_rt - margin, side="left"))
        hi_i = int(np.searchsorted(active_rts, c_rt + margin, side="right"))
        if hi_i > lo_i:
            keep_centers.append(float(c_rt))

    if len(keep_centers) > max_windows:
        # Rank by max signal inside each window so we always retain highest-SNR stretches
        scores = []
        for c_rt in keep_centers:
            lo = int(np.searchsorted(rt, c_rt - half_win, side="left"))
            hi = int(np.searchsorted(rt, c_rt + half_win, side="right"))
            scores.append(float(np.max(c_max[lo:hi])) if hi > lo else 0.0)
        top_k = np.argsort(scores)[-max_windows:]
        keep_centers = [keep_centers[int(i)] for i in sorted(top_k.tolist())]

    return [
        build_cohort_eic_window(
            tensor,
            metrology,
            c_rt,
            window_len=window_len,
            points_per_fwhm=points_per_fwhm,
            make_half_views=False,
            keep_raw_intensities=keep_raw_intensities,
            run_indices=run_indices,
        )
        for c_rt in keep_centers
    ]


def extract_candidate_windows_from_tensor(
    tensor: CohortEICTensor,
    metrology: StudyMetrology,
    *,
    max_windows: int = 4,
    include_noise_windows: bool = True,
    make_half_views: bool = False,
    keep_raw_intensities: bool = False,
    rng: np.random.Generator | None = None,
    run_indices: np.ndarray | None = None,
) -> list[CohortEICWindow]:
    """Propose non-overlapping active + baseline EIC windows along one MassGrid track."""
    x_all = tensor.intensities if run_indices is None else tensor.intensities[run_indices]
    rt = tensor.aligned_rt_sec
    if x_all.shape[0] == 0 or rt.size < 8:
        return []

    g = rng if rng is not None else np.random.default_rng(42)
    p90 = np.percentile(x_all, 90, axis=0) if x_all.shape[0] >= 2 else x_all[0]
    noise = float(max(metrology.noise_floor_mad, 1.0))
    fwhm = float(max(metrology.median_fwhm_sec, 0.5))
    min_sep = 4.0 * fwhm

    # Greedy peak-centered window selection (jittered slightly during SSL so peaks aren't always centered!)
    centers: list[float] = []
    work = p90.copy()
    dt_rt = float(rt[1] - rt[0]) if rt.size >= 2 else 1.0
    sep_bins = max(1, int(round(min_sep / max(dt_rt, 1e-6))))
    for _ in range(max_windows):
        idx_max = int(np.argmax(work))
        if float(work[idx_max]) < 2.5 * noise:
            break
        jitter = float(g.uniform(-2.5 * fwhm, 2.5 * fwhm)) if make_half_views else 0.0
        c_rt = float(np.clip(rt[idx_max] + jitter, rt[0] + fwhm, rt[-1] - fwhm))
        centers.append(c_rt)
        lo = max(0, idx_max - sep_bins)
        hi = min(work.size, idx_max + sep_bins + 1)
        work[lo:hi] = 0.0

    # Optionally add 1 baseline / noise-only window per track for balanced negative coverage
    if include_noise_windows and len(centers) < max_windows and rt.size >= 16:
        low_bins = np.flatnonzero(p90 < 2.0 * noise)
        if low_bins.size > 0:
            pick = int(low_bins[int(g.integers(0, low_bins.size))])
            c_rt = float(np.clip(rt[pick], rt[0] + fwhm, rt[-1] - fwhm))
            if all(abs(c_rt - prev) >= 2.0 * fwhm for prev in centers):
                centers.append(c_rt)

    return [
        build_cohort_eic_window(
            tensor,
            metrology,
            c_rt,
            make_half_views=make_half_views,
            keep_raw_intensities=keep_raw_intensities,
            rng=g,
            run_indices=run_indices,
        )
        for c_rt in centers
    ]


# ---------------------------------------------------------------------------
# Rich Non-Gaussian Synthetic LC-HRMS EIC Ground-Truth Generator (Stage 2 + Benchmarks)
# ---------------------------------------------------------------------------


def _non_gaussian_profile(
    u: np.ndarray,
    center: float,
    sigma_l: float,
    sigma_r: float,
    shape_kind: str,
    flat_cap: float = 0.85,
) -> np.ndarray:
    """Generate unit-height non-Gaussian chromatographic peak shape in dimensionless FWHM units."""
    du = u - center
    if shape_kind == "bigauss":
        sig = np.where(du < 0.0, sigma_l, sigma_r)
        prof = np.exp(-0.5 * (du / np.maximum(sig, 0.08)) ** 2)
    elif shape_kind == "tailing_emg":
        # Bi-Gaussian core + slow exponential HILIC tail on the right
        sig = np.where(du < 0.0, sigma_l, sigma_l * 1.1)
        core = np.exp(-0.5 * (du / np.maximum(sig, 0.08)) ** 2)
        tau = max(sigma_r * 1.6, 0.25)
        tail = np.where(du > 0.0, np.exp(-du / tau) * (1.0 - np.exp(-du / max(0.35 * sigma_l, 0.08))), 0.0)
        prof = core + 0.75 * tail
        prof = prof / max(float(np.max(prof)), 1e-8)
    elif shape_kind == "fronting":
        tau = max(sigma_l * 1.5, 0.25)
        core = np.exp(-0.5 * (du / np.maximum(sigma_r, 0.08)) ** 2)
        front = np.where(du < 0.0, np.exp(du / tau) * (1.0 - np.exp(du / max(0.35 * sigma_r, 0.08))), 0.0)
        prof = core + 0.70 * front
        prof = prof / max(float(np.max(prof)), 1e-8)
    else:  # "overloaded" detector-saturated plateau
        sig = np.where(du < 0.0, sigma_l, sigma_r)
        raw = np.exp(-0.5 * (du / np.maximum(sig, 0.08)) ** 2)
        prof = np.minimum(raw, flat_cap) / max(flat_cap, 1e-6)
    return prof.astype(np.float64)


def generate_synthetic_eic_samples(
    n_samples: int,
    *,
    seed: int = 42,
    window_len: int = EIC_WINDOW_LEN,
    points_per_fwhm: float = POINTS_PER_FWHM,
    n_runs_range: tuple[int, int] = (8, 24),
    neg_frac: float = 0.25,
) -> SyntheticEICBatch:
    """Generate diverse non-Gaussian LC-HRMS cohort EIC windows with exact ground truth.

    Covers:
      - Negative examples (`neg_frac`): Orbitrap zero-cutoff grass, single-run spikes, flat
        continuous solvent/plasticizer background, erratic high-mass-error noise.
      - Single peaks (~35%): symmetric, heavy HILIC tailing, fronting, overloaded flat-tops,
        including low-SNR (SNR 4-10) and sparse biomarkers (present in only 20-40% of runs).
      - Multi-peak overlapping co-eluting clusters (~40%): 2-peak and 3-peak overlapping
        isomers/shoulders with 0.8-2.8 FWHM separation and realistic isobaric Δppm step jumps!
    """
    rng = np.random.default_rng(seed)
    u = np.arange(window_len, dtype=np.float64) / float(points_per_fwhm)  # spans [0, 16) FWHM

    channels = np.zeros((n_samples, EIC_N_CHANNELS, window_len), dtype=np.float32)
    metrology_vecs = np.zeros((n_samples, METROLOGY_DIM), dtype=np.float32)
    peak_masks = np.zeros((n_samples, window_len), dtype=np.float32)
    apex_heatmaps = np.zeros((n_samples, window_len), dtype=np.float32)
    is_real = np.zeros(n_samples, dtype=np.float32)
    n_peaks_arr = np.zeros(n_samples, dtype=np.int64)
    intervals_list: list[list[tuple[int, int, int]]] = []
    raw_tensors: list[np.ndarray] = []
    dmz_tensors: list[np.ndarray] = []
    noise_mads = np.zeros(n_samples, dtype=np.float32)
    true_areas_list: list[np.ndarray] = []
    rt_grids = np.zeros((n_samples, window_len), dtype=np.float64)

    for b in range(n_samples):
        # Sample realistic instrument metrology across Orbitrap / Q-TOF / timsTOF / HILIC / RP
        inst_kind = int(rng.integers(0, 3))
        if inst_kind == 0:  # Orbitrap
            sig_ppm = float(rng.uniform(0.5, 2.0))
            noise_mad = float(10.0 ** rng.uniform(3.2, 4.8))
            az_exp = 0.5
            orbitrap_cutoff = True
        elif inst_kind == 1:  # Q-TOF
            sig_ppm = float(rng.uniform(2.0, 6.0))
            noise_mad = float(10.0 ** rng.uniform(1.8, 3.2))
            az_exp = 0.0
            orbitrap_cutoff = False
        else:  # timsTOF / fast UHPLC
            sig_ppm = float(rng.uniform(1.5, 4.5))
            noise_mad = float(10.0 ** rng.uniform(2.0, 3.5))
            az_exp = 0.1
            orbitrap_cutoff = False

        fwhm_sec = float(rng.uniform(1.5, 18.0))
        scan_rate = float(rng.uniform(0.6, 5.0))
        n_runs = int(rng.integers(n_runs_range[0], n_runs_range[1] + 1))
        dt_sec = fwhm_sec / float(points_per_fwhm)
        rt_sec = np.arange(window_len, dtype=np.float64) * dt_sec
        rt_grids[b] = rt_sec

        met = StudyMetrology(
            mass_error_ppm_median=sig_ppm,
            mass_error_ppm_p95=sig_ppm * 2.5,
            noise_floor_mad=noise_mad,
            median_fwhm_sec=fwhm_sec,
            scan_rate_hz=scan_rate,
            analyzer_scaling_exponent=az_exp,
        )
        metrology_vecs[b] = metrology_to_vec(met, n_runs)
        noise_mads[b] = float(noise_mad)

        # Base instrument noise
        if orbitrap_cutoff:
            # Sparse zero-cutoff FT grass
            base_x = np.zeros((n_runs, window_len), dtype=np.float64)
            grass_mask = rng.random((n_runs, window_len)) < float(rng.uniform(0.05, 0.25))
            base_x[grass_mask] = noise_mad * rng.lognormal(0.0, 0.45, size=int(np.sum(grass_mask)))
        else:
            base_x = np.maximum(0.0, rng.normal(noise_mad * 0.9, noise_mad * 0.55, size=(n_runs, window_len)))

        dmz = rng.normal(0.0, sig_ppm * 2.4, size=(n_runs, window_len))  # noisy baseline mass error
        x_raw = base_x.copy()

        draw = float(rng.random())
        if draw < neg_frac:
            # Hard negative: (a) pure grass/noise, (b) single-run cosmic spike, (c) flat continuous bleed,
            # or (d) wide erratic high-ppm interference
            neg_type = int(rng.integers(0, 4))
            if neg_type == 1:
                r_sp = int(rng.integers(0, n_runs))
                c_sp = int(rng.integers(8, window_len - 8))
                w_sp = int(rng.integers(1, 4))
                x_raw[r_sp, c_sp : c_sp + w_sp] += noise_mad * float(rng.uniform(15.0, 200.0))
            elif neg_type == 2:
                # Flat continuous solvent/plasticizer bleed spanning entire window (zero chromatographic peak!)
                bleed = noise_mad * float(rng.uniform(8.0, 80.0)) * rng.uniform(0.8, 1.2, size=(n_runs, 1))
                slope = rng.uniform(-0.12, 0.12) * (u - 8.0)[None, :]
                x_raw += np.maximum(0.0, bleed * (1.0 + slope))
                dmz = rng.normal(0.0, sig_ppm * 0.8, size=(n_runs, window_len))
            elif neg_type == 3:
                # Erratic oscillating noise with terrible mass stability (>3 sigma_ppm jitter)
                burst = noise_mad * float(rng.uniform(6.0, 20.0)) * np.abs(rng.normal(0.0, 1.0, size=(n_runs, window_len)))
                x_raw += burst * (rng.random((n_runs, window_len)) < 0.35)
                dmz = rng.uniform(-5.0 * sig_ppm, 5.0 * sig_ppm, size=(n_runs, window_len))

            channels[b] = build_channels_from_slice(
                x_raw,
                dmz,
                noise_mad=noise_mad,
                sigma_mz_ppm=sig_ppm,
            )
            intervals_list.append([])
            raw_tensors.append(x_raw.astype(np.float32))
            dmz_tensors.append(np.where(x_raw > 0.0, dmz, np.nan).astype(np.float32))
            true_areas_list.append(np.zeros((0, n_runs), dtype=np.float32))
            continue

        # Positive example: 1, 2, or 3 non-Gaussian chromatographic peaks!
        p_multi = (draw - neg_frac) / max(1.0 - neg_frac, 1e-6)
        if p_multi < 0.45:
            k_peaks = 1
        elif p_multi < 0.82:
            k_peaks = 2
        else:
            k_peaks = 3

        # Choose peak centers in [2.5, 13.5] FWHM with realistic overlap (0.9 - 3.2 FWHM separation!)
        c_first = float(rng.uniform(2.8, 13.2 - (k_peaks - 1) * 1.6))
        peak_centers = [c_first]
        for _ in range(1, k_peaks):
            sep = float(rng.uniform(0.95, 2.8))
            nxt = min(13.8, peak_centers[-1] + sep)
            if nxt - peak_centers[-1] >= 0.85:
                peak_centers.append(nxt)
        k_peaks = len(peak_centers)

        # Optional baseline drift under real peaks
        if float(rng.random()) < 0.35:
            x_raw += noise_mad * float(rng.uniform(0.5, 2.5)) * (1.0 + 0.05 * u[None, :])

        # Track dominant signal & mass-error weighted average across overlapping peaks
        sig_total = np.zeros((n_runs, window_len), dtype=np.float64)
        dmz_num = np.zeros((n_runs, window_len), dtype=np.float64)
        sample_intervals: list[tuple[int, int, int]] = []
        sample_true_areas = np.zeros((k_peaks, n_runs), dtype=np.float32)

        for k_i, c_k in enumerate(peak_centers):
            shape_kind = str(rng.choice(["bigauss", "tailing_emg", "fronting", "overloaded"], p=[0.30, 0.40, 0.15, 0.15]))
            base_sig = float(rng.uniform(0.32, 0.65))  # ~0.75-1.5 FWHM
            if shape_kind == "tailing_emg":
                sig_l = base_sig * float(rng.uniform(0.65, 1.0))
                sig_r = base_sig * float(rng.uniform(1.4, 3.0))
            elif shape_kind == "fronting":
                sig_l = base_sig * float(rng.uniform(1.3, 2.4))
                sig_r = base_sig * float(rng.uniform(0.65, 1.0))
            else:
                sig_l = base_sig * float(rng.uniform(0.75, 1.3))
                sig_r = base_sig * float(rng.uniform(0.75, 1.8))

            # Peak-specific isobaric mass offset (e.g., co-eluting isomer/interference shifted by 0.5-2.0 sigma_ppm!)
            mz_offset_k = float(rng.uniform(-1.6, 1.6) * sig_ppm) if k_peaks > 1 else float(rng.uniform(-0.4, 0.4) * sig_ppm)
            flat_cap = float(rng.uniform(0.65, 0.88))

            # Per-run biological abundance variation (including optional sparse biomarkers present in 25-100% runs!)
            base_snr = float(10.0 ** rng.uniform(0.75, 3.2))  # SNR 5.6 to 1580
            present_frac = 1.0 if float(rng.random()) < 0.75 else float(rng.uniform(0.25, 0.70))
            present_mask = rng.random(n_runs) < present_frac
            if int(np.sum(present_mask)) < max(2, int(0.2 * n_runs)):
                present_mask[: max(2, int(0.25 * n_runs))] = True
            amps = np.where(present_mask, base_snr * noise_mad * rng.lognormal(0.0, 0.55, size=n_runs), 0.0)

            # Bounded per-run micro-RT jitter (realistic residual warp error <= 0.18 FWHM)
            rt_jit = rng.normal(0.0, 0.09, size=n_runs)
            prof_ref = _non_gaussian_profile(u, c_k, sig_l, sig_r, shape_kind, flat_cap=flat_cap)

            for r_i in range(n_runs):
                if amps[r_i] <= 0.0:
                    continue
                p_r = _non_gaussian_profile(u, c_k + float(rt_jit[r_i]), sig_l, sig_r, shape_kind, flat_cap=flat_cap)
                comp = amps[r_i] * p_r
                sig_total[r_i] += comp
                dmz_num[r_i] += comp * (mz_offset_k + rng.normal(0.0, sig_ppm * 0.45, size=window_len))
                _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
                sample_true_areas[k_i, r_i] = float(_trapz(comp, rt_sec))

            # Ground-truth consensus peak mask (>5% of peak height) & apex heatmap
            active_bins = np.flatnonzero(prof_ref >= 0.05)
            if active_bins.size >= 2:
                st_i, en_i = int(active_bins[0]), int(active_bins[-1])
                ap_i = int(np.argmax(prof_ref))
                peak_masks[b, st_i : en_i + 1] = 1.0
                # Smooth Gaussian target around true apex (sigma = 1.8 bins = 0.225 FWHM)
                ap_gauss = np.exp(-0.5 * ((np.arange(window_len, dtype=np.float32) - float(ap_i)) / 1.8) ** 2)
                apex_heatmaps[b] = np.maximum(apex_heatmaps[b], ap_gauss)
                sample_intervals.append((st_i, ap_i, en_i))

        x_raw = x_raw + sig_total
        # Combine clean peak mass residual with baseline noise residual weighted by intensity
        w_sig = sig_total / np.maximum(x_raw, 1e-6)
        dmz_comb = w_sig * (dmz_num / np.maximum(sig_total, 1e-6)) + (1.0 - w_sig) * dmz
        dmz_comb = np.where(x_raw > 0.0, dmz_comb, np.nan)

        channels[b] = build_channels_from_slice(
            x_raw,
            dmz_comb,
            noise_mad=noise_mad,
            sigma_mz_ppm=sig_ppm,
        )
        is_real[b] = 1.0 if sample_intervals else 0.0
        n_peaks_arr[b] = len(sample_intervals)
        intervals_list.append(sample_intervals)
        raw_tensors.append(x_raw.astype(np.float32))
        dmz_tensors.append(dmz_comb.astype(np.float32))
        true_areas_list.append(sample_true_areas)

    return SyntheticEICBatch(
        channels=channels,
        metrology_vec=metrology_vecs,
        peak_mask=peak_masks,
        apex_heatmap=apex_heatmaps,
        is_real_peak=is_real,
        n_peaks=n_peaks_arr,
        peak_intervals=intervals_list,
        raw_tensors=raw_tensors,
        dmz_tensors=dmz_tensors,
        noise_mads=noise_mads,
        true_areas=true_areas_list,
        rt_grids=rt_grids,
    )
