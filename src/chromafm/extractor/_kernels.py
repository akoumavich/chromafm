"""Optional Numba JIT-compiled C-speed kernels for ChromaFM Phase 1.

Automatically activated whenever `numba` is installed (e.g. on SageMaker / `pip install chromafm[perf]`),
with exact numerical parity against the pure-NumPy reference paths.
"""

from __future__ import annotations

import numpy as np

try:
    from numba import njit

    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore[no-redef]
        def _wrap(fn):
            return fn

        return _wrap


@njit(cache=True)
def pava_nondecreasing_jit(y: np.ndarray) -> np.ndarray:
    """Exact O(L) Pool Adjacent Violators Algorithm for non-decreasing isotonic projection."""
    n = y.shape[0]
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    if n == 1:
        out[0] = y[0]
        return out

    sums = np.empty(n, dtype=np.float64)
    counts = np.empty(n, dtype=np.int64)
    top = 0

    for i in range(n):
        sums[top] = y[i]
        counts[top] = 1
        top += 1
        while top >= 2 and (sums[top - 2] / counts[top - 2]) > (sums[top - 1] / counts[top - 1]):
            sums[top - 2] += sums[top - 1]
            counts[top - 2] += counts[top - 1]
            top -= 1

    pos = 0
    for b in range(top):
        val = sums[b] / counts[b]
        c = counts[b]
        for _ in range(c):
            out[pos] = val
            pos += 1
    return out


@njit(cache=True)
def project_unimodal_jit(y: np.ndarray, apex_idx: int) -> np.ndarray:
    """Exact L2 projection onto non-negative unimodal curves with apex at apex_idx."""
    n = y.shape[0]
    arr = np.empty(n, dtype=np.float64)
    for i in range(n):
        v = y[i]
        arr[i] = v if v > 0.0 else 0.0
    if n <= 2:
        return arr

    if apex_idx < 0:
        apex_idx = 0
        best = arr[0]
        for i in range(1, n):
            if arr[i] > best:
                best = arr[i]
                apex_idx = i
    elif apex_idx >= n:
        apex_idx = n - 1

    out = np.empty(n, dtype=np.float64)
    if apex_idx > 0:
        left = pava_nondecreasing_jit(arr[: apex_idx + 1])
        for i in range(apex_idx + 1):
            out[i] = left[i]
    else:
        out[0] = arr[0]

    if apex_idx < n - 1:
        m = n - apex_idx
        rev = np.empty(m, dtype=np.float64)
        for i in range(m):
            rev[i] = arr[n - 1 - i]
        right_rev = pava_nondecreasing_jit(rev)
        for i in range(m):
            out[apex_idx + i] = right_rev[m - 1 - i]
        if arr[apex_idx] > out[apex_idx]:
            out[apex_idx] = arr[apex_idx]

    for i in range(n):
        if out[i] < 0.0:
            out[i] = 0.0
    return out


@njit(cache=True)
def _shift_array_jit(y: np.ndarray, shift_pts: float) -> np.ndarray:
    """Linearly interpolate y(grid - shift_pts) with zero padding."""
    n = y.shape[0]
    out = np.zeros(n, dtype=np.float64)
    if abs(shift_pts) < 1e-9:
        for i in range(n):
            out[i] = y[i]
        return out
    for i in range(n):
        pos = i - shift_pts
        if pos < 0.0 or pos > n - 1:
            out[i] = 0.0
        else:
            lo = int(np.floor(pos))
            hi = lo + 1
            if hi >= n:
                out[i] = y[n - 1]
            else:
                frac = pos - lo
                out[i] = y[lo] * (1.0 - frac) + y[hi] * frac
    return out


@njit(cache=True)
def _trapz_uniform_jit(y: np.ndarray, dt: float) -> float:
    n = y.shape[0]
    if n < 2:
        return 0.0
    acc = 0.5 * (y[0] + y[n - 1])
    for i in range(1, n - 1):
        acc += y[i]
    return acc * dt


@njit(cache=True)
def materialize_run_track_jit(
    w_rts: np.ndarray,
    vals: np.ndarray,
    mzs: np.ndarray,
    aligned_t0: float,
    aligned_dt: float,
    n_t: int,
    consensus_mz: float,
    max_gap_sec: float,
    eps_rt: float,
    out_int: np.ndarray,
    out_res: np.ndarray,
) -> None:
    """Warp one sparse run track onto a uniform aligned RT grid in O(len(w_rts)) C speed."""
    n_pts = w_rts.shape[0]
    if n_pts == 0 or n_t == 0 or aligned_dt <= 0.0:
        return

    inv_dt = 1.0 / aligned_dt
    inv_cmz_ppm = 1e6 / consensus_mz

    if n_pts == 1:
        pos = int(np.rint((w_rts[0] - aligned_t0) * inv_dt))
        if 0 <= pos < n_t and abs((aligned_t0 + pos * aligned_dt) - w_rts[0]) <= max_gap_sec:
            v0 = np.float32(vals[0])
            if v0 > out_int[pos]:
                out_int[pos] = v0
                out_res[pos] = np.float32((mzs[0] - consensus_mz) * inv_cmz_ppm)
        return

    seg_start = 0
    while seg_start < n_pts:
        seg_end = seg_start + 1
        while seg_end < n_pts and (w_rts[seg_end] - w_rts[seg_end - 1]) <= max_gap_sec:
            seg_end += 1

        t_first = w_rts[seg_start]
        t_last = w_rts[seg_end - 1]
        if seg_end - seg_start == 1:
            pos = int(np.rint((t_first - aligned_t0) * inv_dt))
            if 0 <= pos < n_t and abs((aligned_t0 + pos * aligned_dt) - t_first) <= max_gap_sec:
                v0 = np.float32(vals[seg_start])
                if v0 > out_int[pos]:
                    out_int[pos] = v0
                    out_res[pos] = np.float32((mzs[seg_start] - consensus_mz) * inv_cmz_ppm)
            seg_start = seg_end
            continue

        lo = int(np.ceil((t_first - eps_rt - aligned_t0) * inv_dt))
        hi = int(np.floor((t_last + eps_rt - aligned_t0) * inv_dt)) + 1
        if lo < 0:
            lo = 0
        if hi > n_t:
            hi = n_t

        cursor = seg_start
        for g_idx in range(lo, hi):
            tg = aligned_t0 + g_idx * aligned_dt
            if tg <= t_first:
                # Left zero-pad ramp [t_first - eps_rt, t_first]
                if eps_rt > 0.0 and tg > t_first - eps_rt:
                    frac = (tg - (t_first - eps_rt)) / eps_rt
                    iv = frac * vals[seg_start]
                    im = mzs[seg_start]
                else:
                    iv = 0.0
                    im = mzs[seg_start]
            elif tg >= t_last:
                # Right zero-pad ramp [t_last, t_last + eps_rt]
                if eps_rt > 0.0 and tg < t_last + eps_rt:
                    frac = ((t_last + eps_rt) - tg) / eps_rt
                    iv = frac * vals[seg_end - 1]
                    im = mzs[seg_end - 1]
                else:
                    iv = 0.0
                    im = mzs[seg_end - 1]
            else:
                while cursor + 1 < seg_end and w_rts[cursor + 1] < tg:
                    cursor += 1
                t0_s = w_rts[cursor]
                t1_s = w_rts[cursor + 1]
                denom = t1_s - t0_s
                frac = (tg - t0_s) / denom if denom > 1e-12 else 0.0
                iv = vals[cursor] * (1.0 - frac) + vals[cursor + 1] * frac
                im = mzs[cursor] * (1.0 - frac) + mzs[cursor + 1] * frac

            if iv > 0.0:
                iv32 = np.float32(iv)
                if iv32 > out_int[g_idx]:
                    out_int[g_idx] = iv32
                out_res[g_idx] = np.float32((im - consensus_mz) * inv_cmz_ppm)

        seg_start = seg_end


@njit(cache=True)
def integrate_isolated_peak_jit(
    X_full: np.ndarray,
    X_win: np.ndarray,
    active_rows: np.ndarray,
    w_start: int,
    t0: float,
    dt: float,
    max_shift_pts: float,
) -> tuple[
    np.ndarray,  # h_full (win_len,)
    int,  # b_start
    int,  # b_end
    np.ndarray,  # shifts_sec (N,)
    np.ndarray,  # active_cos (N_act,)
    np.ndarray,  # sample_areas (N,)
    np.ndarray,  # sample_heights (N,)
    np.ndarray,  # eic_patches (N, 32)
]:
    """Compiled C-speed Rank-1 micro-shift consensus integration + 32-pt patch extraction."""
    n_samples = X_win.shape[0]
    win_len = X_win.shape[1]
    n_full_t = X_full.shape[1]
    n_act = active_rows.shape[0]

    shifts_pts = np.zeros(n_samples, dtype=np.float64)
    active_cos = np.zeros(n_act, dtype=np.float64)

    # Row norms and maxes for active samples
    X_act = np.empty((n_act, win_len), dtype=np.float64)
    x_norms = np.empty(n_act, dtype=np.float64)
    w_act = np.empty(n_act, dtype=np.float64)
    h = np.zeros(win_len, dtype=np.float64)
    w_tot = 0.0

    for a in range(n_act):
        r = active_rows[a]
        sq = 0.0
        rmax = 0.0
        for j in range(win_len):
            v = X_win[r, j]
            X_act[a, j] = v
            sq += v * v
            if v > rmax:
                rmax = v
            h[j] += v
        x_norms[a] = np.sqrt(sq)
        w_act[a] = rmax
        w_tot += rmax

    for j in range(win_len):
        h[j] /= max(n_act, 1)
    h = project_unimodal_jit(h, -1)

    step = 0.5
    n_steps = int(np.floor(max_shift_pts / step))
    n_s = 2 * n_steps + 1 if n_steps > 0 else 1
    shifts_grid = np.empty(n_s, dtype=np.float64)
    for si in range(n_s):
        shifts_grid[si] = (si - n_steps) * step if n_steps > 0 else 0.0
    zero_idx = n_steps if n_steps > 0 else 0

    H_bank = np.empty((n_s, win_len), dtype=np.float64)

    for _it in range(3):
        hn = 0.0
        for j in range(win_len):
            hn += h[j] * h[j]
        hn = np.sqrt(hn)
        if hn <= 1e-12:
            break
        h_unit = h / hn

        for si in range(n_s):
            hs = _shift_array_jit(h_unit, shifts_grid[si])
            hsn = 0.0
            for j in range(win_len):
                hsn += hs[j] * hs[j]
            hsn = np.sqrt(hsn)
            if hsn > 1e-12:
                for j in range(win_len):
                    H_bank[si, j] = hs[j] / hsn
            else:
                for j in range(win_len):
                    H_bank[si, j] = 0.0

        aligned_sum = np.zeros(win_len, dtype=np.float64)
        for a in range(n_act):
            xn = x_norms[a]
            if xn <= 1e-12:
                active_cos[a] = 0.0
                shifts_pts[active_rows[a]] = 0.0
                continue
            inv_xn = 1.0 / xn
            # Score zero shift first
            base_dot = 0.0
            for j in range(win_len):
                base_dot += X_act[a, j] * H_bank[zero_idx, j]
            base_c = base_dot * inv_xn
            best_c = base_c
            best_si = zero_idx
            for si in range(n_s):
                if si == zero_idx:
                    continue
                dot = 0.0
                for j in range(win_len):
                    dot += X_act[a, j] * H_bank[si, j]
                c = dot * inv_xn
                if c > best_c:
                    best_c = c
                    best_si = si
            if best_c > base_c + 0.004:
                chosen_s = shifts_grid[best_si]
                active_cos[a] = best_c
            else:
                chosen_s = 0.0
                active_cos[a] = base_c
            shifts_pts[active_rows[a]] = chosen_s

            # Shift active sample back by -chosen_s -> sample at j + chosen_s
            wa = w_act[a]
            if abs(chosen_s) < 1e-9:
                for j in range(win_len):
                    aligned_sum[j] += wa * X_act[a, j]
            else:
                for j in range(win_len):
                    pos = j + chosen_s
                    if 0.0 <= pos <= win_len - 1:
                        lo = int(np.floor(pos))
                        hi = lo + 1
                        if hi >= win_len:
                            val = X_act[a, win_len - 1]
                        else:
                            frac = pos - lo
                            val = X_act[a, lo] * (1.0 - frac) + X_act[a, hi] * frac
                        aligned_sum[j] += wa * val

        if w_tot <= 1e-12:
            break
        for j in range(win_len):
            aligned_sum[j] /= w_tot
        h = project_unimodal_jit(aligned_sum, -1)

    # Center median shift of active rows around 0
    act_s_arr = np.empty(n_act, dtype=np.float64)
    for a in range(n_act):
        act_s_arr[a] = shifts_pts[active_rows[a]]
    med_s = float(np.median(act_s_arr))
    if abs(med_s) >= 0.25:
        for a in range(n_act):
            shifts_pts[active_rows[a]] -= med_s
        h = project_unimodal_jit(_shift_array_jit(h, med_s), -1)

    # Profile bounds at 1.5% apex height
    apex = 0
    pmax = h[0]
    for j in range(1, win_len):
        if h[j] > pmax:
            pmax = h[j]
            apex = j
    thr = 0.015 * pmax
    b_start = apex
    while b_start > 0 and h[b_start - 1] > thr:
        b_start -= 1
    if b_start > 0 and h[b_start] > 0.5 * thr:
        b_start -= 1
    b_end = apex
    while b_end < win_len - 1 and h[b_end + 1] > thr:
        b_end += 1
    if b_end < win_len - 1 and h[b_end] > 0.5 * thr:
        b_end += 1
    if b_end - b_start < 2:
        b_start = max(0, apex - 1)
        b_end = min(win_len - 1, apex + 1)

    sub_len = b_end - b_start + 1
    k_edge = min(3, max(1, sub_len // 5))
    shifts_sec = shifts_pts * dt
    sample_areas = np.zeros(n_samples, dtype=np.float64)
    sample_heights = np.zeros(n_samples, dtype=np.float64)
    eic_patches = np.zeros((n_samples, 32), dtype=np.float32)

    y_raw = np.empty(sub_len, dtype=np.float64)
    patch_raw = np.empty(32, dtype=np.float64)
    base_idx_start = w_start + b_start

    for i in range(n_samples):
        s_pts = shifts_pts[i]
        y_max = 0.0
        if abs(s_pts) < 1e-6:
            for j in range(sub_len):
                v = float(X_full[i, base_idx_start + j])
                y_raw[j] = v
                if v > y_max:
                    y_max = v
        else:
            for j in range(sub_len):
                pos = base_idx_start + j + s_pts
                if 0.0 <= pos <= n_full_t - 1:
                    lo = int(np.floor(pos))
                    hi = lo + 1
                    if hi >= n_full_t:
                        v = float(X_full[i, n_full_t - 1])
                    else:
                        frac = pos - lo
                        v = float(X_full[i, lo]) * (1.0 - frac) + float(X_full[i, hi]) * frac
                else:
                    v = 0.0
                y_raw[j] = v
                if v > y_max:
                    y_max = v

        if y_max > 0.0:
            b_left = y_raw[0]
            for j in range(1, k_edge):
                if y_raw[j] < b_left:
                    b_left = y_raw[j]
            cap = 0.12 * y_max
            if b_left > cap:
                b_left = cap

            b_right = y_raw[sub_len - 1]
            for j in range(sub_len - k_edge, sub_len - 1):
                if y_raw[j] < b_right:
                    b_right = y_raw[j]
            if b_right > cap:
                b_right = cap

            area_acc = 0.0
            h_max_corr = 0.0
            denom_l = max(sub_len - 1, 1)
            for j in range(sub_len):
                if b_left == 0.0 and b_right == 0.0:
                    vc = y_raw[j]
                else:
                    bl = b_left + (b_right - b_left) * (j / denom_l)
                    vc = y_raw[j] - bl
                    if vc < 0.0:
                        vc = 0.0
                if vc > h_max_corr:
                    h_max_corr = vc
                if j == 0 or j == sub_len - 1:
                    area_acc += 0.5 * vc
                else:
                    area_acc += vc
            sample_areas[i] = area_acc * dt
            sample_heights[i] = h_max_corr

        # Extract 32-pt EIC patch
        for p in range(32):
            pos = base_idx_start + (p / 31.0) * (sub_len - 1) + s_pts
            if 0.0 <= pos <= n_full_t - 1:
                lo = int(np.floor(pos))
                hi = lo + 1
                if hi >= n_full_t:
                    v = float(X_full[i, n_full_t - 1])
                else:
                    frac = pos - lo
                    v = float(X_full[i, lo]) * (1.0 - frac) + float(X_full[i, hi]) * frac
            else:
                v = 0.0
            patch_raw[p] = v
        p0 = patch_raw[0]
        p31 = patch_raw[31]
        for p in range(32):
            bl = p0 + (p31 - p0) * (p / 31.0)
            vc = patch_raw[p] - bl
            eic_patches[i, p] = np.float32(vc if vc > 0.0 else 0.0)

    return h, b_start, b_end, shifts_sec, active_cos, sample_areas, sample_heights, eic_patches


@njit(cache=True)
def mcr_als_k2_jit(
    X_win: np.ndarray,
    dt: float,
    H_init: np.ndarray,
    active_rows: np.ndarray,
    max_shift_pts: float,
    active_thr: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compiled C-speed 2-component Unimodal Shift-Invariant MCR-ALS (closed-form K=2 NNLS)."""
    n_samples = X_win.shape[0]
    win_len = X_win.shape[1]
    n_act = active_rows.shape[0]

    H = H_init.copy()
    W = np.zeros((n_samples, 2), dtype=np.float64)
    shifts_pts = np.zeros((n_samples, 2), dtype=np.float64)

    n_coarse = int(np.floor(max_shift_pts))
    n_s = 2 * n_coarse + 1 if n_coarse >= 1 else 1
    coarse_shifts = np.empty(n_s, dtype=np.float64)
    for si in range(n_s):
        coarse_shifts[si] = float(si - n_coarse) if n_coarse >= 1 else 0.0
    zero_s = n_coarse if n_coarse >= 1 else 0

    row_max = np.empty(n_samples, dtype=np.float64)
    y_sq = np.empty(n_samples, dtype=np.float64)
    for i in range(n_samples):
        rm = 0.0
        sq = 0.0
        for j in range(win_len):
            v = X_win[i, j]
            if v > rm:
                rm = v
            sq += v * v
        row_max[i] = rm
        y_sq[i] = sq

    H0_bank = np.empty((n_s, win_len), dtype=np.float64)
    H1_bank = np.empty((n_s, win_len), dtype=np.float64)
    g00 = np.empty(n_s, dtype=np.float64)
    g11 = np.empty(n_s, dtype=np.float64)
    g01 = np.empty(n_s, dtype=np.float64)

    prev_loss = 1e300
    for _it in range(7):
        for si in range(n_s):
            s_val = coarse_shifts[si]
            h0s = _shift_array_jit(H[0], s_val)
            h1s = _shift_array_jit(H[1], s_val)
            s00 = 0.0
            s11 = 0.0
            s01 = 0.0
            for j in range(win_len):
                H0_bank[si, j] = h0s[j]
                H1_bank[si, j] = h1s[j]
                s00 += h0s[j] * h0s[j]
                s11 += h1s[j] * h1s[j]
                s01 += h0s[j] * h1s[j]
            g00[si] = s00 if s00 > 1e-15 else 1e-15
            g11[si] = s11 if s11 > 1e-15 else 1e-15
            g01[si] = s01

        total_loss = 0.0
        for i in range(n_samples):
            best_si = zero_s
            best_w0 = 0.0
            best_w1 = 0.0
            best_red = -1.0
            base_red = -1.0
            base_w0 = 0.0
            base_w1 = 0.0

            s_start = 0 if row_max[i] >= active_thr else zero_s
            s_stop = n_s if row_max[i] >= active_thr else zero_s + 1

            for si in range(s_start, s_stop):
                b0 = 0.0
                b1 = 0.0
                for j in range(win_len):
                    yv = X_win[i, j]
                    b0 += yv * H0_bank[si, j]
                    b1 += yv * H1_bank[si, j]
                a00 = g00[si]
                a11 = g11[si]
                a01 = g01[si]
                det = a00 * a11 - a01 * a01
                if det > 1e-15:
                    w0_i = (a11 * b0 - a01 * b1) / det
                    w1_i = (a00 * b1 - a01 * b0) / det
                else:
                    w0_i = -1.0
                    w1_i = -1.0

                if w0_i >= 0.0 and w1_i >= 0.0:
                    w0_c = w0_i
                    w1_c = w1_i
                    red_c = w0_c * b0 + w1_c * b1
                else:
                    w0_b = b0 / a00 if b0 > 0.0 else 0.0
                    r1 = w0_b * b0
                    w1_b = b1 / a11 if b1 > 0.0 else 0.0
                    r2 = w1_b * b1
                    if r1 >= r2:
                        w0_c = w0_b
                        w1_c = 0.0
                        red_c = r1
                    else:
                        w0_c = 0.0
                        w1_c = w1_b
                        red_c = r2

                if si == zero_s:
                    base_red = red_c
                    base_w0 = w0_c
                    base_w1 = w1_c
                if red_c > best_red:
                    best_red = red_c
                    best_si = si
                    best_w0 = w0_c
                    best_w1 = w1_c

            rem_base = y_sq[i] - base_red
            if rem_base < 0.0:
                rem_base = 0.0
            if row_max[i] >= active_thr and best_red > base_red + 0.01 * rem_base:
                chosen_s = coarse_shifts[best_si]
                W[i, 0] = best_w0
                W[i, 1] = best_w1
                loss_i = y_sq[i] - best_red
            else:
                chosen_s = 0.0
                W[i, 0] = base_w0
                W[i, 1] = base_w1
                loss_i = rem_base
            shifts_pts[i, 0] = chosen_s
            shifts_pts[i, 1] = chosen_s
            if loss_i > 0.0:
                total_loss += loss_i

        # H-step
        for k in range(2):
            other_k = 1 - k
            num = np.zeros(win_len, dtype=np.float64)
            den = 0.0
            for a in range(n_act):
                i = active_rows[a]
                wik = W[i, k]
                if wik <= 1e-9:
                    continue
                sik = shifts_pts[i, k]
                w_oth = W[i, other_k]
                h_oth = _shift_array_jit(H[other_k], sik) if w_oth > 0.0 else np.zeros(win_len, dtype=np.float64)
                for j in range(win_len):
                    pos = j + sik
                    if 0.0 <= pos <= win_len - 1:
                        lo = int(np.floor(pos))
                        hi = lo + 1
                        if hi >= win_len:
                            xv = X_win[i, win_len - 1]
                            ov = h_oth[win_len - 1]
                        else:
                            frac = pos - lo
                            xv = X_win[i, lo] * (1.0 - frac) + X_win[i, hi] * frac
                            ov = h_oth[lo] * (1.0 - frac) + h_oth[hi] * frac
                        rk = xv - w_oth * ov
                        if rk > 0.0:
                            num[j] += wik * rk
                den += wik * wik

            if den > 1e-12:
                for j in range(win_len):
                    num[j] /= den
                h_new = project_unimodal_jit(num, -1)
                area_k = _trapz_uniform_jit(h_new, dt)
                if area_k > 1e-12:
                    inv_a = 1.0 / area_k
                    for j in range(win_len):
                        H[k, j] = h_new[j] * inv_a
                    for i in range(n_samples):
                        W[i, k] *= area_k

        rel = abs(prev_loss - total_loss) / max(prev_loss, 1e-12)
        prev_loss = total_loss
        if rel < 2e-3:
            break

    # Final exact W pass & reconstruction cosine on active rows
    sample_recon_cos = np.zeros(n_act, dtype=np.float64)
    for i in range(n_samples):
        s_i = shifts_pts[i, 0]
        h0 = _shift_array_jit(H[0], s_i)
        h1 = _shift_array_jit(H[1], s_i)
        s00 = 0.0
        s11 = 0.0
        s01 = 0.0
        b0 = 0.0
        b1 = 0.0
        for j in range(win_len):
            s00 += h0[j] * h0[j]
            s11 += h1[j] * h1[j]
            s01 += h0[j] * h1[j]
            b0 += X_win[i, j] * h0[j]
            b1 += X_win[i, j] * h1[j]
        if s00 < 1e-15:
            s00 = 1e-15
        if s11 < 1e-15:
            s11 = 1e-15
        det = s00 * s11 - s01 * s01
        w0_i = (s11 * b0 - s01 * b1) / det if det > 1e-15 else -1.0
        w1_i = (s00 * b1 - s01 * b0) / det if det > 1e-15 else -1.0
        if w0_i >= 0.0 and w1_i >= 0.0:
            W[i, 0] = w0_i
            W[i, 1] = w1_i
        else:
            w0_b = b0 / s00 if b0 > 0.0 else 0.0
            w1_b = b1 / s11 if b1 > 0.0 else 0.0
            if w0_b * b0 >= w1_b * b1:
                W[i, 0] = w0_b
                W[i, 1] = 0.0
            else:
                W[i, 0] = 0.0
                W[i, 1] = w1_b

    for a in range(n_act):
        i = active_rows[a]
        s_i = shifts_pts[i, 0]
        h0 = _shift_array_jit(H[0], s_i)
        h1 = _shift_array_jit(H[1], s_i)
        dot = 0.0
        rn2 = 0.0
        for j in range(win_len):
            rv = W[i, 0] * h0[j] + W[i, 1] * h1[j]
            dot += rv * X_win[i, j]
            rn2 += rv * rv
        denom = np.sqrt(rn2 * y_sq[i])
        sample_recon_cos[a] = dot / denom if denom > 1e-12 else 0.0

    return H, W, shifts_pts, sample_recon_cos
