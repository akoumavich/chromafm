"""Label-free metabolomics batch correction baselines (ComBat & QC-RLSC).

Used exclusively as fair, publication-standard Raw MS1 + Batch Correction baselines in
Phase 2 evaluations and embedding visualizations:
  1. `combat_batch_correct`: Parametric Empirical-Bayes ComBat (Johnson et al., 2007)
     using known technical batch IDs (zero phenotype covariates -> zero label leakage).
  2. `qc_rlsc_drift_correct`: Pooled-QC Robust LOESS Signal Correction (Dunn et al., 2011)
     fit strictly on Pooled-QC injections along run order (zero biological samples used).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def combat_batch_correct(
    x: np.ndarray,
    batch_ids: Sequence[str] | np.ndarray,
    *,
    max_iter: int = 30,
    tol: float = 1e-4,
) -> np.ndarray:
    """Parametric Empirical-Bayes ComBat location-scale batch adjustment (pure NumPy).

    Args:
        x: Feature matrix of shape ``(N_samples, N_features)`` in log/standardized space.
        batch_ids: Technical batch identifier per sample (length ``N_samples``).
        max_iter: Maximum empirical-Bayes fixed-point iterations per batch.
        tol: Convergence tolerance on ``gamma*`` and ``delta2*``.

    Returns:
        Batch-corrected float32 matrix of shape ``(N_samples, N_features)``.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 4 or arr.shape[1] == 0:
        return np.asarray(x, dtype=np.float32).copy()

    n_samples, n_feats = arr.shape
    batches = [str(b or "").strip() for b in batch_ids]
    if len(batches) != n_samples:
        raise ValueError(f"batch_ids length ({len(batches)}) != x.shape[0] ({n_samples})")

    valid_b = [i for i, b in enumerate(batches) if b and b.lower() not in {"unknown", "na", "none", "nan"}]
    uniq_batches = sorted({batches[i] for i in valid_b})
    if len(uniq_batches) < 2:
        return arr.astype(np.float32)

    clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    grand_mean = np.mean(clean, axis=0)
    grand_std = np.std(clean, axis=0)
    active = grand_std > 1e-8
    if not np.any(active):
        return clean.astype(np.float32)

    z = np.zeros_like(clean)
    z[:, active] = (clean[:, active] - grand_mean[active]) / grand_std[active]
    z_adj = z.copy()

    z_act = z[:, active]
    for b_name in uniq_batches:
        idx = np.array([i for i, b in enumerate(batches) if b == b_name], dtype=np.int64)
        nb = int(idx.size)
        if nb == 0:
            continue
        zb = z_act[idx]  # (nb, F_act)
        gamma_hat = np.mean(zb, axis=0)
        if nb >= 2:
            delta2_hat = np.var(zb, axis=0, ddof=1)
        else:
            delta2_hat = np.ones_like(gamma_hat)
        # Bound variance floor on sparse LC-MS features so a batch with 95% zeros never divides by ~0.01
        delta2_hat = np.clip(delta2_hat, 0.25, 16.0)
        # Identify sparse-in-batch features (<20% of runs deviating from batch median) -> location-only adjustment
        zb_med = np.median(zb, axis=0, keepdims=True)
        sparse_in_batch = np.mean(np.abs(zb - zb_med) > 1e-6, axis=0) < 0.20

        # Empirical-Bayes hyperpriors across active features in batch b
        gamma_bar = float(np.mean(gamma_hat))
        tau2 = float(max(np.var(gamma_hat), 1e-6))

        m_b = float(np.mean(delta2_hat))
        s2_b = float(max(np.var(delta2_hat), 1e-6))
        lam_b = float(np.clip((m_b * m_b + 2.0 * s2_b) / s2_b, 2.1, 1e4))
        theta_b = float(np.clip((m_b**3 + m_b * s2_b) / s2_b, 1e-4, 1e4))

        g_old = gamma_hat.copy()
        d2_old = delta2_hat.copy()
        if nb >= 2:
            for _ in range(max_iter):
                g_new = (nb * tau2 * gamma_hat + d2_old * gamma_bar) / (nb * tau2 + d2_old)
                sum_sq = np.sum((zb - g_new[None, :]) ** 2, axis=0)
                d2_new = (theta_b + 0.5 * sum_sq) / (0.5 * nb + lam_b - 1.0)
                d2_new = np.clip(d2_new, 0.25, 16.0)
                diff = max(
                    float(np.max(np.abs(g_new - g_old) / np.maximum(np.abs(g_old), 1e-3))),
                    float(np.max(np.abs(d2_new - d2_old) / np.maximum(np.abs(d2_old), 1e-3))),
                )
                g_old, d2_old = g_new, d2_new
                if diff < tol:
                    break
        else:
            g_old = (tau2 * gamma_hat + gamma_bar) / (tau2 + 1.0)
            d2_old = np.ones_like(g_old)

        d2_old = np.where(sparse_in_batch, 1.0, d2_old)
        scale = np.sqrt(np.clip(d2_old, 0.25, 16.0))
        z_adj[np.ix_(idx, active)] = (zb - g_old[None, :]) / scale[None, :]

    out = clean.copy()
    out[:, active] = z_adj[:, active] * grand_std[active] + grand_mean[active]
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _loess_predict_matrix(
    t_qc: np.ndarray,
    y_qc: np.ndarray,
    t_eval: np.ndarray,
    *,
    span: float = 0.45,
    n_robust_iters: int = 2,
) -> np.ndarray:
    """Vectorized robust local-linear tricube LOESS simultaneously across all F features."""
    n_qc, n_feats = y_qc.shape
    k = max(4, min(n_qc, int(np.ceil(float(span) * n_qc))))
    t_min, t_max = float(np.min(t_qc)), float(np.max(t_qc))
    t_span = max(t_max - t_min, 1e-8)

    # Normalize timestamps to [0, 1] for numerically well-conditioned local linear fits
    tq = (t_qc - t_min) / t_span
    te = np.clip((t_eval - t_min) / t_span, 0.0, 1.0)  # flat extrapolation outside QC range

    def _base_weights(t_targets: np.ndarray) -> np.ndarray:
        dist = np.abs(t_targets[:, None] - tq[None, :])  # (M, n_qc)
        if k < n_qc:
            bw = np.partition(dist, k - 1, axis=1)[:, k - 1]
        else:
            bw = np.max(dist, axis=1)
        bw = np.maximum(bw, 1e-6)
        u = np.clip(dist / bw[:, None], 0.0, 1.0)
        return (1.0 - u**3) ** 3

    def _fit_eval(w_mat: np.ndarray, r_weights: np.ndarray) -> np.ndarray:
        # w_mat: (M, n_qc), r_weights: (n_qc, F)
        m_pts = w_mat.shape[0]
        preds = np.empty((m_pts, n_feats), dtype=np.float64)
        for i in range(m_pts):
            wi = w_mat[i][:, None] * r_weights  # (n_qc, F)
            sw = np.sum(wi, axis=0)
            s_t = np.sum(wi * tq[:, None], axis=0)
            s_t2 = np.sum(wi * (tq[:, None] ** 2), axis=0)
            s_y = np.sum(wi * y_qc, axis=0)
            s_ty = np.sum(wi * tq[:, None] * y_qc, axis=0)

            det = sw * s_t2 - s_t * s_t
            w_mean = s_y / np.maximum(sw, 1e-12)
            # Ridge-guarded local linear evaluation at te[i]; falls back to weighted mean if collinear
            good = (det > 1e-10) & (sw > 1e-8)
            slope = np.zeros(n_feats, dtype=np.float64)
            intercept = w_mean.copy()
            if np.any(good):
                slope[good] = (sw[good] * s_ty[good] - s_t[good] * s_y[good]) / det[good]
                intercept[good] = (s_y[good] - slope[good] * s_t[good]) / sw[good]
            preds[i] = intercept + slope * te[i]
        return preds

    w_qc = _base_weights(tq)
    w_eval = _base_weights(te)
    r_w = np.ones((n_qc, n_feats), dtype=np.float64)

    for _ in range(max(0, int(n_robust_iters))):
        fit_qc = _fit_eval(w_qc, r_w)
        resid = np.abs(y_qc - fit_qc)
        mad = np.median(resid, axis=0, keepdims=True)
        scale = np.maximum(6.0 * mad, 1e-6)
        u_r = np.clip(resid / scale, 0.0, 1.0)
        r_w = np.where(mad > 1e-8, (1.0 - u_r**2) ** 2, 1.0)
        # Never zero out all QC weights for a feature
        all_zero = np.sum(r_w, axis=0) < 1e-6
        if np.any(all_zero):
            r_w[:, all_zero] = 1.0

    return _fit_eval(w_eval, r_w)


def qc_rlsc_drift_correct(
    x: np.ndarray,
    qc_mask: np.ndarray,
    run_order: np.ndarray | None = None,
    *,
    span: float = 0.45,
    n_robust_iters: int = 2,
) -> np.ndarray:
    """Pooled-QC Robust LOESS Signal Correction (Dunn et al., 2011) in log/standardized space.

    Fits smooth injection-order drift strictly on Pooled-QCs (zero biological runs or labels
    used in the fit) and subtracts each feature's QC drift deviation relative to its QC median.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 4 or arr.shape[1] == 0:
        return np.asarray(x, dtype=np.float32).copy()

    qmask = np.asarray(qc_mask, dtype=bool)
    if qmask.shape[0] != arr.shape[0] or int(np.sum(qmask)) < 4:
        return arr.astype(np.float32)

    n_runs = arr.shape[0]
    t = np.arange(n_runs, dtype=np.float64) if run_order is None else np.asarray(run_order, dtype=np.float64)
    if t.shape[0] != n_runs or not np.all(np.isfinite(t)):
        t = np.arange(n_runs, dtype=np.float64)

    t_qc = t[qmask]
    if float(np.max(t_qc) - np.min(t_qc)) <= 1e-12:
        return arr.astype(np.float32)

    clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    y_qc = clean[qmask]
    qc_med = np.median(y_qc, axis=0)
    # Only adjust features with non-trivial variation across Pooled-QCs (skip all-zero QC xenobiotics)
    qc_std = np.std(y_qc, axis=0)
    active = qc_std > 1e-6
    if not np.any(active):
        return clean.astype(np.float32)

    drift_hat = _loess_predict_matrix(
        t_qc,
        y_qc[:, active],
        t,
        span=span,
        n_robust_iters=n_robust_iters,
    )
    out = clean.copy()
    out[:, active] = clean[:, active] - (drift_hat - qc_med[None, active])
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
