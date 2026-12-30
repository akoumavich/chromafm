"""Frozen MS2 embedding bridge (DreaMS + high-res spectral projection) and cross-study alignment pairs.

Used ONLY during Phase 2 pretraining & evaluation:
1. Embeds paired DDA MS2 spectra (`paired_ms2.parquet`) per study-assay into `ms2_embeddings.parquet`
   for MS1 -> MS2 chemical distillation (inference stays 100% MS1-only).
2. Discovers ground-truth cross-study feature alignment pairs (`cross_study_alignment_pairs.parquet`)
   across distinct studies via O(N log N) precursor m/z windowing + MS2 embedding cosine + exact
   Modified Cosine verification.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from chromafm.corpus.worker import _parse_s3_uri, s3_download_file, s3_object_exists, s3_upload_file

try:
    from numba import njit as _numba_njit  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional speedup when numba is installed
    _numba_njit = None


if _numba_njit is not None:

    @_numba_njit(nogil=True, cache=True)
    def _modified_cosine_numba(
        mz_a: np.ndarray,
        int_a: np.ndarray,
        prec_a: float,
        mz_b: np.ndarray,
        int_b: np.ndarray,
        prec_b: float,
        tol_da: float,
    ) -> tuple[float, int]:
        na_len = mz_a.size
        nb_len = mz_b.size
        if na_len == 0 or nb_len == 0:
            return 0.0, 0

        wa = np.empty(na_len, dtype=np.float64)
        sa2 = 0.0
        for i in range(na_len):
            v = float(int_a[i])
            w = np.sqrt(v) if v > 0.0 else 0.0
            wa[i] = w
            sa2 += w * w
        if sa2 <= 0.0:
            return 0.0, 0
        inv_na = 1.0 / np.sqrt(sa2)
        for i in range(na_len):
            wa[i] *= inv_na

        wb = np.empty(nb_len, dtype=np.float64)
        sb2 = 0.0
        for j in range(nb_len):
            v = float(int_b[j])
            w = np.sqrt(v) if v > 0.0 else 0.0
            wb[j] = w
            sb2 += w * w
        if sb2 <= 0.0:
            return 0.0, 0
        inv_nb = 1.0 / np.sqrt(sb2)
        for j in range(nb_len):
            wb[j] *= inv_nb

        order_b = np.argsort(mz_b)
        sb = np.empty(nb_len, dtype=np.float64)
        for k in range(nb_len):
            sb[k] = mz_b[order_b[k]]

        shift = prec_b - prec_a
        n_shifts = 1 if abs(shift) <= tol_da * 0.5 else 2
        shifts = np.empty(n_shifts, dtype=np.float64)
        shifts[0] = 0.0
        if n_shifts == 2:
            shifts[1] = shift

        # Pass 1: count candidate peak pairs
        n_cand = 0
        for s_idx in range(n_shifts):
            s_val = shifts[s_idx]
            for i in range(na_len):
                target = mz_a[i] + s_val
                lo = np.searchsorted(sb, target - tol_da, side="left")
                hi = np.searchsorted(sb, target + tol_da, side="right")
                if hi > lo:
                    n_cand += hi - lo

        if n_cand == 0:
            return 0.0, 0

        # Pass 2: materialize candidates and greedy 1-to-1 match by descending weight product
        prods = np.empty(n_cand, dtype=np.float64)
        c_a = np.empty(n_cand, dtype=np.int32)
        c_b = np.empty(n_cand, dtype=np.int32)
        pos = 0
        for s_idx in range(n_shifts):
            s_val = shifts[s_idx]
            for i in range(na_len):
                target = mz_a[i] + s_val
                lo = np.searchsorted(sb, target - tol_da, side="left")
                hi = np.searchsorted(sb, target + tol_da, side="right")
                for p in range(lo, hi):
                    j = order_b[p]
                    prods[pos] = wa[i] * wb[j]
                    c_a[pos] = i
                    c_b[pos] = j
                    pos += 1

        cand_ord = np.argsort(-prods)
        used_a = np.zeros(na_len, dtype=np.uint8)
        used_b = np.zeros(nb_len, dtype=np.uint8)
        score = 0.0
        matched = 0
        for k in range(n_cand):
            idx_c = cand_ord[k]
            ia = c_a[idx_c]
            ib = c_b[idx_c]
            if used_a[ia] != 0 or used_b[ib] != 0:
                continue
            used_a[ia] = 1
            used_b[ib] = 1
            score += prods[idx_c]
            matched += 1

        if score > 1.0:
            score = 1.0
        return score, matched
else:
    _modified_cosine_numba = None


def write_paired_ms2_mgf(
    df: pd.DataFrame,
    mgf_path: Path,
    *,
    polarity: str = "positive",
    max_peaks: int = 100,
    min_peaks: int = 2,
) -> list[str]:
    """Export paired_ms2 DataFrame rows to a standard .mgf file for DreaMS / GNPS interoperability.

    Returns the ordered list of feature_ids written to the MGF file.
    """
    charge = "1-" if polarity.lower().startswith("neg") else "1+"
    written_ids: list[str] = []
    mgf_path.parent.mkdir(parents=True, exist_ok=True)

    with open(mgf_path, "w", encoding="utf-8") as fh:
        for idx, row in enumerate(df.itertuples(index=False)):
            fid = str(getattr(row, "feature_id", f"F{idx}"))
            prec_mz = float(getattr(row, "precursor_mz", 0.0) or 0.0)
            rt_sec = float(getattr(row, "ms2_rt_sec", getattr(row, "apex_rt_sec", 0.0)) or 0.0)
            mzs_raw = getattr(row, "fragment_mzs", None)
            ints_raw = getattr(row, "fragment_intensities", None)
            if prec_mz <= 0.0 or mzs_raw is None or ints_raw is None:
                continue

            mzs = np.asarray(mzs_raw, dtype=np.float64)
            ints = np.asarray(ints_raw, dtype=np.float64)
            valid = np.isfinite(mzs) & np.isfinite(ints) & (mzs > 0.0) & (ints > 0.0)
            mzs, ints = mzs[valid], ints[valid]
            if mzs.size < min_peaks:
                continue

            if mzs.size > max_peaks:
                top_idx = np.argpartition(ints, -max_peaks)[-max_peaks:]
                mzs = mzs[top_idx]
                ints = ints[top_idx]
            order = np.argsort(mzs)
            mzs = mzs[order]
            ints = ints[order]
            max_i = float(np.max(ints))
            if max_i <= 0.0:
                continue
            ints = (ints / max_i) * 100.0

            fh.write("BEGIN IONS\n")
            fh.write(f"TITLE={fid}\n")
            fh.write(f"FEATURE_ID={fid}\n")
            fh.write(f"SCANS={idx + 1}\n")
            fh.write(f"PEPMASS={prec_mz:.6f}\n")
            fh.write(f"RTINSECONDS={rt_sec:.3f}\n")
            fh.write(f"CHARGE={charge}\n")
            for mz_v, int_v in zip(mzs, ints, strict=True):
                fh.write(f"{mz_v:.6f} {int_v:.4f}\n")
            fh.write("END IONS\n\n")
            written_ids.append(fid)

    return written_ids


def dreams_available() -> bool:
    """Return True if the official Pluskal Lab `dreams` package is importable."""
    try:
        import dreams.api  # noqa: F401  # type: ignore[import-not-found]

        return True
    except Exception:
        return False


def embed_mgf_with_dreams(mgf_path: Path, *, batch_size: int = 256) -> np.ndarray:
    """Compute frozen L2-normalized DreaMS embeddings (N, 1024) from an MGF file."""
    import dreams.api as dapi  # type: ignore[import-not-found]

    fn = getattr(dapi, "dreams_embeddings", None) or getattr(dapi, "compute_dreams_embeddings", None)
    if fn is None:
        raise RuntimeError("Installed `dreams.api` exposes neither `dreams_embeddings` nor `compute_dreams_embeddings`.")

    try:
        embs = fn(str(mgf_path), batch_size=batch_size)
    except TypeError:
        embs = fn(str(mgf_path))

    arr = np.asarray(embs, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    out = arr / np.maximum(norms, 1e-12)
    # Release any cached Lightning/CUDA allocations from per-MGF DreaMS calls so long runs stay at full speed.
    del embs, arr
    gc.collect()
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return out


def embed_spectra_highres_projection(
    df: pd.DataFrame,
    *,
    dim: int = 256,
    seed: int = 42,
    min_peaks: int = 2,
) -> tuple[list[str], np.ndarray]:
    """Zero-dependency high-res fragment + neutral-loss continuous Fourier/hash spectral embedder.

    Uses multi-scale continuous sinusoidal projections of both fragment m/z and neutral losses
    (precursor_mz - fragment_mz), weighted by sqrt(rel_intensity). Serves as a deterministic
    CPU fallback and secondary physical check alongside frozen DreaMS embeddings.
    """
    rng = np.random.default_rng(seed)
    half = dim // 2
    # Multi-scale frequencies spanning 0.01 Da mass defects up to 200 Da structural blocks.
    frag_freqs = np.exp(rng.uniform(np.log(0.005), np.log(25.0), size=half // 2)).astype(np.float64)
    loss_freqs = np.exp(rng.uniform(np.log(0.005), np.log(25.0), size=half // 2)).astype(np.float64)
    frag_phase = rng.uniform(0.0, 2.0 * np.pi, size=half // 2).astype(np.float64)
    loss_phase = rng.uniform(0.0, 2.0 * np.pi, size=half // 2).astype(np.float64)

    fids: list[str] = []
    vecs: list[np.ndarray] = []

    for idx, row in enumerate(df.itertuples(index=False)):
        fid = str(getattr(row, "feature_id", f"F{idx}"))
        prec_mz = float(getattr(row, "precursor_mz", 0.0) or 0.0)
        mzs_raw = getattr(row, "fragment_mzs", None)
        ints_raw = getattr(row, "fragment_intensities", None)
        if prec_mz <= 0.0 or mzs_raw is None or ints_raw is None:
            continue
        mzs = np.asarray(mzs_raw, dtype=np.float64)
        ints = np.asarray(ints_raw, dtype=np.float64)
        valid = np.isfinite(mzs) & np.isfinite(ints) & (mzs > 0.0) & (ints > 0.0)
        mzs, ints = mzs[valid], ints[valid]
        if mzs.size < min_peaks:
            continue
        if mzs.size > 100:
            top_idx = np.argpartition(ints, -100)[-100:]
            mzs, ints = mzs[top_idx], ints[top_idx]

        w = np.sqrt(ints / max(float(np.max(ints)), 1e-12))
        w = w / max(float(np.sum(w)), 1e-12)

        # Fragment m/z continuous Fourier features
        ang_f = np.outer(mzs, frag_freqs) + frag_phase[None, :]
        vf = np.concatenate([w @ np.cos(ang_f), w @ np.sin(ang_f)])

        # Neutral-loss (precursor - fragment) continuous Fourier features
        losses = np.clip(prec_mz - mzs, 0.0, 1500.0)
        ang_l = np.outer(losses, loss_freqs) + loss_phase[None, :]
        vl = np.concatenate([w @ np.cos(ang_l), w @ np.sin(ang_l)])

        vec = np.concatenate([vf, vl]).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        fids.append(fid)
        vecs.append(vec)

    if not vecs:
        return [], np.zeros((0, dim), dtype=np.float32)
    return fids, np.stack(vecs, axis=0)


def modified_cosine_similarity(
    mz_a: np.ndarray,
    int_a: np.ndarray,
    prec_a: float,
    mz_b: np.ndarray,
    int_b: np.ndarray,
    prec_b: float,
    *,
    tol_da: float = 0.015,
) -> tuple[float, int]:
    """Exact greedy 1-to-1 Modified Cosine similarity (direct + precursor-shifted peaks, sqrt-weighted)."""
    if mz_a.size == 0 or mz_b.size == 0:
        return 0.0, 0

    if _modified_cosine_numba is not None:
        sc, nm = _modified_cosine_numba(
            np.ascontiguousarray(mz_a, dtype=np.float64),
            np.ascontiguousarray(int_a, dtype=np.float32),
            float(prec_a),
            np.ascontiguousarray(mz_b, dtype=np.float64),
            np.ascontiguousarray(int_b, dtype=np.float32),
            float(prec_b),
            float(tol_da),
        )
        return float(sc), int(nm)

    wa = np.sqrt(np.maximum(int_a.astype(np.float64), 0.0))
    wb = np.sqrt(np.maximum(int_b.astype(np.float64), 0.0))
    na = float(np.linalg.norm(wa))
    nb = float(np.linalg.norm(wb))
    if na <= 0.0 or nb <= 0.0:
        return 0.0, 0
    wa = wa / na
    wb = wb / nb

    shift = float(prec_b - prec_a)
    candidates: list[tuple[float, int, int]] = []
    # Direct peak matches and precursor-mass-shifted matches
    shifts = (0.0,) if abs(shift) <= tol_da * 0.5 else (0.0, shift)
    order_b = np.argsort(mz_b)
    sb = mz_b[order_b]

    for s in shifts:
        shifted_a = mz_a + s
        lo = np.searchsorted(sb, shifted_a - tol_da, side="left")
        hi = np.searchsorted(sb, shifted_a + tol_da, side="right")
        for i in range(mz_a.size):
            if hi[i] <= lo[i]:
                continue
            for pos in range(int(lo[i]), int(hi[i])):
                j = int(order_b[pos])
                candidates.append((float(wa[i] * wb[j]), i, j))

    if not candidates:
        return 0.0, 0

    candidates.sort(key=lambda x: x[0], reverse=True)
    used_a: set[int] = set()
    used_b: set[int] = set()
    score = 0.0
    matched = 0
    for prod, i, j in candidates:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        score += prod
        matched += 1
    return float(min(score, 1.0)), matched


def embed_paired_ms2_df(
    df: pd.DataFrame,
    *,
    study_id: str,
    unit_id: str,
    polarity: str = "positive",
    backend: str = "auto",
    batch_size: int = 256,
    fallback_dim: int = 256,
) -> tuple[pd.DataFrame, str]:
    """Embed all valid spectra in one study-assay's paired_ms2 DataFrame.

    Args:
        backend: "auto" (DreaMS if installed else highres_proj), "dreams", or "highres_proj".
    """
    if df.empty:
        empty = pd.DataFrame(
            columns=["unit_id", "study_id", "feature_id", "polarity", "precursor_mz", "apex_rt_sec", "embed_model", "embedding"]
        )
        return empty, backend

    use_dreams = (backend == "dreams") or (backend == "auto" and dreams_available())
    if backend == "dreams" and not dreams_available():
        raise ImportError(
            "Requested backend='dreams' but `dreams` is not installed. "
            "Install Pluskal Lab DreaMS (`pip install git+https://github.com/pluskal-lab/DreaMS.git`) or use --backend highres_proj."
        )

    if use_dreams:
        with tempfile.TemporaryDirectory(prefix="chromafm_mgf_") as tmp:
            mgf_p = Path(tmp) / f"{unit_id}.mgf"
            fids = write_paired_ms2_mgf(df, mgf_p, polarity=polarity)
            if not fids:
                return pd.DataFrame(), "dreams"
            embs = embed_mgf_with_dreams(mgf_p, batch_size=batch_size)
            model_name = "dreams"
    else:
        fids, embs = embed_spectra_highres_projection(df, dim=fallback_dim)
        model_name = f"highres_proj_{fallback_dim}"

    if not fids:
        return pd.DataFrame(), model_name

    fid_to_row = {str(r.feature_id): r for r in df.itertuples(index=False)}
    out_rows: list[dict[str, object]] = []
    for fid, vec in zip(fids, embs, strict=True):
        r = fid_to_row[fid]
        out_rows.append(
            {
                "unit_id": unit_id,
                "study_id": study_id,
                "feature_id": fid,
                "polarity": polarity,
                "precursor_mz": float(r.precursor_mz),
                "apex_rt_sec": float(getattr(r, "apex_rt_sec", getattr(r, "ms2_rt_sec", 0.0))),
                "embed_model": model_name,
                # Store float32 1D ndarray (PyArrow writes compact list<float> without 36 KB/row Python list overhead).
                "embedding": vec.astype(np.float32),
            }
        )
    return pd.DataFrame(out_rows), model_name


def build_cross_study_alignment_pairs(
    embeddings_df: pd.DataFrame,
    spectra_lookup: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, float]] | None = None,
    *,
    emb_matrix: np.ndarray | None = None,
    precursor_tol_ppm: float = 10.0,
    min_precursor_tol_da: float = 0.005,
    min_embed_cosine: float = 0.85,
    min_mod_cosine: float = 0.60,
    min_matched_peaks: int = 3,
    max_pairs_per_feature: int = 10,
) -> pd.DataFrame:
    """Discover ground-truth cross-study chemical alignment pairs via O(N log N) precursor windowing.

    Never pairs features from the same study (`study_a != study_b`) and never pairs opposite polarities.
    When `spectra_lookup` is provided, verifies every candidate pair with exact Modified Cosine.
    """
    cols = [
        "study_a",
        "unit_a",
        "feature_a",
        "mz_a",
        "rt_sec_a",
        "study_b",
        "unit_b",
        "feature_b",
        "mz_b",
        "rt_sec_b",
        "delta_ppm",
        "embed_cosine",
        "mod_cosine",
        "n_matched_peaks",
        "embed_model",
    ]
    if embeddings_df.empty or len(embeddings_df) < 2:
        return pd.DataFrame(columns=cols)

    sort_order = np.argsort(embeddings_df["precursor_mz"].to_numpy(dtype=np.float64), kind="mergesort")
    df = embeddings_df.iloc[sort_order].reset_index(drop=True)
    mzs = df["precursor_mz"].to_numpy(dtype=np.float64)
    rts = df["apex_rt_sec"].to_numpy(dtype=np.float64)
    studies = df["study_id"].astype(str).to_numpy()
    units = df["unit_id"].astype(str).to_numpy()
    fids = df["feature_id"].astype(str).to_numpy()
    pols = df["polarity"].astype(str).to_numpy()
    models = df["embed_model"].astype(str).to_numpy()

    if emb_matrix is not None:
        emb_mat = np.asarray(emb_matrix[sort_order], dtype=np.float32)
    else:
        emb_mat = np.stack([np.asarray(v, dtype=np.float32) for v in df["embedding"]], axis=0)
    emb_norms = np.linalg.norm(emb_mat, axis=1, keepdims=True)
    emb_mat /= np.maximum(emb_norms, 1e-12)

    n = len(df)
    tol_da = np.maximum(mzs * (precursor_tol_ppm * 1e-6), min_precursor_tol_da)
    right_idx = np.searchsorted(mzs, mzs + tol_da, side="right").astype(np.int64)

    # Integer-code studies and polarities for fast vectorized GPU/CPU masking
    study_codes = pd.factorize(studies, sort=False)[0].astype(np.int32)
    pol_codes = np.zeros(n, dtype=np.int8)
    pol_codes[pols == "positive"] = 1
    pol_codes[pols == "negative"] = 2

    t0 = time.perf_counter()
    use_cuda = False
    torch_mod = None
    if n >= 2048:
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                use_cuda = True
                torch_mod = torch
        except Exception:
            use_cuda = False

    cand_i_parts: list[np.ndarray] = []
    cand_j_parts: list[np.ndarray] = []
    cand_cos_parts: list[np.ndarray] = []

    if use_cuda and torch_mod is not None:
        torch = torch_mod
        block_rows = 2048
        col_chunk = 8192
        next_log = 250_000
        cand_total = 0
        print(
            f"[align] GPU block-band cosine search on {n:,} spectra (tol={precursor_tol_ppm}ppm, min_cos={min_embed_cosine})...",
            flush=True,
        )
        with torch.no_grad():
            for s in range(0, n, block_rows):
                e = min(n, s + block_rows)
                max_hi = int(right_idx[e - 1])
                if max_hi <= s + 1:
                    continue
                b_len = e - s
                a_t = torch.from_numpy(emb_mat[s:e]).to(device="cuda", dtype=torch.float32)
                ri_t = torch.from_numpy(right_idx[s:e]).to(device="cuda")
                st_a = torch.from_numpy(study_codes[s:e]).to(device="cuda")
                pl_a = torch.from_numpy(pol_codes[s:e]).to(device="cuda")
                row_g = torch.arange(s, e, device="cuda", dtype=torch.int64)

                best_vals: object | None = None
                best_js: object | None = None

                for c0 in range(s, max_hi, col_chunk):
                    c1 = min(max_hi, c0 + col_chunk)
                    b_t = torch.from_numpy(emb_mat[c0:c1]).to(device="cuda", dtype=torch.float32)
                    sim = a_t @ b_t.T  # (b_len, w_len)
                    col_g = torch.arange(c0, c1, device="cuda", dtype=torch.int64)
                    st_b = torch.from_numpy(study_codes[c0:c1]).to(device="cuda")
                    pl_b = torch.from_numpy(pol_codes[c0:c1]).to(device="cuda")

                    valid = (col_g[None, :] > row_g[:, None]) & (col_g[None, :] < ri_t[:, None])
                    valid &= st_b[None, :] != st_a[:, None]
                    valid &= (pl_a[:, None] == 0) | (pl_b[None, :] == 0) | (pl_a[:, None] == pl_b[None, :])
                    valid &= sim >= min_embed_cosine

                    sim.masked_fill_(~valid, -2.0)
                    k_stripe = min(max_pairs_per_feature, c1 - c0)
                    s_vals, s_idx = torch.topk(sim, k=k_stripe, dim=1)
                    s_js = s_idx + c0

                    if best_vals is None:
                        best_vals = s_vals
                        best_js = s_js
                    else:
                        cat_v = torch.cat([best_vals, s_vals], dim=1)
                        cat_j = torch.cat([best_js, s_js], dim=1)
                        k_keep = min(max_pairs_per_feature, cat_v.shape[1])
                        best_vals, top_pos = torch.topk(cat_v, k=k_keep, dim=1)
                        best_js = torch.gather(cat_j, 1, top_pos)

                if best_vals is not None and best_js is not None:
                    hit_mask = best_vals >= min_embed_cosine
                    r_loc, c_loc = torch.nonzero(hit_mask, as_tuple=True)
                    if r_loc.numel() > 0:
                        ci = (r_loc + s).cpu().numpy().astype(np.int64)
                        cj = best_js[r_loc, c_loc].cpu().numpy().astype(np.int64)
                        cc = best_vals[r_loc, c_loc].cpu().numpy().astype(np.float32)
                        cand_i_parts.append(ci)
                        cand_j_parts.append(cj)
                        cand_cos_parts.append(cc)
                        cand_total += ci.size

                if e >= next_log or e == n:
                    print(
                        f"  [align] GPU search {e:,}/{n:,} | candidates={cand_total:,} | {time.perf_counter() - t0:.1f}s",
                        flush=True,
                    )
                    next_log += 250_000
        torch.cuda.empty_cache()
    else:
        for i in range(n):
            hi = int(right_idx[i])
            if hi <= i + 1:
                continue
            js = np.arange(i + 1, hi, dtype=np.int64)
            mask = study_codes[js] != study_codes[i]
            pi = pol_codes[i]
            if pi != 0:
                mask &= (pol_codes[js] == pi) | (pol_codes[js] == 0)
            js = js[mask]
            if js.size == 0:
                continue

            cos_vals = emb_mat[js] @ emb_mat[i]
            hit_mask = cos_vals >= min_embed_cosine
            if not np.any(hit_mask):
                continue

            hit_js = js[hit_mask]
            hit_cos = cos_vals[hit_mask]
            order = np.argsort(hit_cos)[::-1][:max_pairs_per_feature]
            sel_j = hit_js[order]
            sel_c = hit_cos[order].astype(np.float32)
            cand_i_parts.append(np.full(sel_j.size, i, dtype=np.int64))
            cand_j_parts.append(sel_j)
            cand_cos_parts.append(sel_c)

    if not cand_i_parts:
        return pd.DataFrame(columns=cols)

    cand_i = np.concatenate(cand_i_parts)
    cand_j = np.concatenate(cand_j_parts)
    cand_cos = np.concatenate(cand_cos_parts)
    del cand_i_parts, cand_j_parts, cand_cos_parts, emb_mat

    n_cand = cand_i.size
    keep_mask = np.ones(n_cand, dtype=bool)
    mod_cos_arr = np.full(n_cand, np.nan, dtype=np.float64)
    n_match_arr = np.full(n_cand, -1, dtype=np.int32)

    if spectra_lookup is not None:
        t_mc = time.perf_counter()
        # Pre-index spectra_lookup by sorted row index for O(1) array access inside workers
        spec_by_idx: list[tuple[np.ndarray, np.ndarray, float] | None] = [
            spectra_lookup.get((units[k], fids[k])) for k in range(n)
        ]

        def _verify_chunk(bounds: tuple[int, int]) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray]:
            lo_c, hi_c = bounds
            m = hi_c - lo_c
            k_loc = np.ones(m, dtype=bool)
            mc_loc = np.full(m, np.nan, dtype=np.float64)
            nm_loc = np.full(m, -1, dtype=np.int32)
            for off in range(m):
                idx_p = lo_c + off
                sa = spec_by_idx[int(cand_i[idx_p])]
                if sa is None:
                    continue
                sb = spec_by_idx[int(cand_j[idx_p])]
                if sb is None:
                    continue
                mc, nm = modified_cosine_similarity(sa[0], sa[1], sa[2], sb[0], sb[1], sb[2])
                if mc < min_mod_cosine or nm < min_matched_peaks:
                    k_loc[off] = False
                else:
                    mc_loc[off] = round(mc, 4)
                    nm_loc[off] = nm
            return lo_c, hi_c, k_loc, mc_loc, nm_loc

        if n_cand >= 5000:
            # Trigger Numba JIT compilation once on main thread before spawning worker threads
            if _modified_cosine_numba is not None:
                _dummy_mz = np.array([100.0], dtype=np.float64)
                _dummy_in = np.array([1.0], dtype=np.float32)
                _modified_cosine_numba(_dummy_mz, _dummy_in, 100.0, _dummy_mz, _dummy_in, 100.0, 0.015)

            n_threads = min(16, max(1, os.cpu_count() or 4))
            chunk_sz = 25_000
            chunks = [(lo, min(n_cand, lo + chunk_sz)) for lo in range(0, n_cand, chunk_sz)]
            print(
                f"[align] Verifying {n_cand:,} candidate pairs with Modified Cosine ({n_threads} threads, numba={_modified_cosine_numba is not None})...",
                flush=True,
            )
            done_c = 0
            next_mc_log = 250_000
            with ThreadPoolExecutor(max_workers=n_threads) as pool:
                for lo_c, hi_c, k_loc, mc_loc, nm_loc in pool.map(_verify_chunk, chunks):
                    keep_mask[lo_c:hi_c] = k_loc
                    mod_cos_arr[lo_c:hi_c] = mc_loc
                    n_match_arr[lo_c:hi_c] = nm_loc
                    done_c += hi_c - lo_c
                    if done_c >= next_mc_log or done_c == n_cand:
                        print(
                            f"  [align] ModCosine verified {done_c:,}/{n_cand:,} | kept={int(keep_mask[:done_c].sum()):,} | {time.perf_counter() - t_mc:.1f}s",
                            flush=True,
                        )
                        next_mc_log += 250_000
        else:
            _, _, keep_mask, mod_cos_arr, n_match_arr = _verify_chunk((0, n_cand))

    ki = cand_i[keep_mask]
    kj = cand_j[keep_mask]
    kc = cand_cos[keep_mask]
    if ki.size == 0:
        return pd.DataFrame(columns=cols)

    kmc = mod_cos_arr[keep_mask]
    knm = n_match_arr[keep_mask]
    delta_ppm = np.abs(mzs[kj] - mzs[ki]) / np.maximum(mzs[ki], 1.0) * 1e6

    mod_col: object = [None if np.isnan(v) else float(v) for v in kmc] if np.isnan(kmc).any() else kmc
    nm_col: object = [None if v < 0 else int(v) for v in knm] if (knm < 0).any() else knm

    out = pd.DataFrame(
        {
            "study_a": studies[ki],
            "unit_a": units[ki],
            "feature_a": fids[ki],
            "mz_a": np.round(mzs[ki], 6),
            "rt_sec_a": np.round(rts[ki], 3),
            "study_b": studies[kj],
            "unit_b": units[kj],
            "feature_b": fids[kj],
            "mz_b": np.round(mzs[kj], 6),
            "rt_sec_b": np.round(rts[kj], 3),
            "delta_ppm": np.round(delta_ppm, 3),
            "embed_cosine": np.round(kc.astype(np.float64), 4),
            "mod_cosine": mod_col,
            "n_matched_peaks": nm_col,
            "embed_model": models[ki],
        }
    )
    return out.sort_values(["embed_cosine", "delta_ppm"], ascending=[False, True]).reset_index(drop=True)


def _discover_paired_ms2_units(corpus_location: str) -> list[tuple[str, str]]:
    """Return list of (unit_id, paired_ms2_uri_or_path) under an s3:// or local corpus."""
    units: list[tuple[str, str]] = []
    if corpus_location.startswith("s3://"):
        import boto3  # type: ignore[import-not-found]

        bucket, base_key = _parse_s3_uri(corpus_location)
        prefix = f"{base_key}/" if base_key else ""
        client = boto3.client("s3")
        paginator = client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                key = str(obj["Key"])
                if key.endswith("/paired_ms2.parquet") and "/_logs/" not in key:
                    unit_id = key.rsplit("/", 2)[-2]
                    units.append((unit_id, f"s3://{bucket}/{key}"))
        return sorted(units)

    root = Path(corpus_location)
    if not root.exists():
        return []
    for p in sorted(root.glob("*/paired_ms2.parquet")):
        units.append((p.parent.name, str(p)))
    return units


def _infer_unit_polarity(unit_id: str, runs_meta_path: Path | None) -> str:
    if runs_meta_path is not None and runs_meta_path.exists():
        try:
            mdf = pd.read_parquet(runs_meta_path, columns=["polarity"])
            pols = [str(p) for p in mdf["polarity"].dropna().unique() if str(p) in ("positive", "negative")]
            if len(pols) == 1:
                return pols[0]
        except Exception:
            pass
    low = unit_id.lower()
    if "neg" in low and "pos" not in low:
        return "negative"
    if "pos" in low and "neg" not in low:
        return "positive"
    return "unknown"


def _select_top_ms2_rows(
    ms2_df: pd.DataFrame,
    features_path: Path | None,
    max_spectra: int,
) -> pd.DataFrame:
    """Keep the top `max_spectra` highest-quality consensus MS2 rows (ranked by feature DQS & area)."""
    if max_spectra <= 0 or len(ms2_df) <= max_spectra:
        return ms2_df

    scores = np.zeros(len(ms2_df), dtype=np.float64)
    used_features = False
    if features_path is not None and features_path.exists():
        try:
            fdf = pd.read_parquet(features_path)
            if not fdf.empty and "feature_id" in fdf.columns:
                area_cols = [c for c in fdf.columns if c.startswith("datafile:") and c.endswith(":area")]
                dqs = fdf["dqs"].to_numpy(dtype=np.float64) if "dqs" in fdf.columns else np.ones(len(fdf))
                if area_cols:
                    mean_area = np.nanmean(fdf[area_cols].to_numpy(dtype=np.float64), axis=1)
                    f_score = dqs * np.log1p(np.maximum(mean_area, 0.0))
                else:
                    f_score = dqs
                score_map = dict(zip(fdf["feature_id"].astype(str), f_score, strict=True))
                scores = np.array([score_map.get(str(fid), 0.0) for fid in ms2_df["feature_id"]], dtype=np.float64)
                used_features = bool(np.any(scores > 0.0))
        except Exception:
            used_features = False

    if not used_features:
        # Fallback: rank by fragment count * log1p(total fragment intensity)
        for i, row in enumerate(ms2_df.itertuples(index=False)):
            ints = getattr(row, "fragment_intensities", None)
            if ints is not None:
                arr = np.asarray(ints, dtype=np.float64)
                scores[i] = min(arr.size, 50) * np.log1p(float(np.sum(np.maximum(arr, 0.0))))

    top_idx = np.argpartition(scores, -max_spectra)[-max_spectra:]
    top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
    return ms2_df.iloc[top_idx].reset_index(drop=True)


def run_corpus_ms2_pipeline(
    corpus_location: str,
    *,
    backend: str = "auto",
    batch_size: int = 256,
    max_spectra_per_unit: int = 3000,
    skip_existing: bool = True,
    precursor_tol_ppm: float = 10.0,
    min_embed_cosine: float = 0.85,
    min_mod_cosine: float = 0.60,
    verify_mod_cosine: bool = True,
    work_dir: Path | str = "/tmp/chromafm_ms2_embed",
    num_shards: int = 1,
    shard_idx: int = 0,
    embed_only: bool = False,
) -> dict[str, object]:
    """End-to-end S3/local MS2 embedding + cross-study alignment pair generator (supports multi-GPU sharding)."""
    is_s3 = corpus_location.startswith("s3://")
    base = corpus_location.rstrip("/")
    wroot = Path(work_dir)
    wroot.mkdir(parents=True, exist_ok=True)

    units = _discover_paired_ms2_units(corpus_location)
    if num_shards > 1:
        units = [u for i, u in enumerate(units) if (i % num_shards) == shard_idx]
    if not units:
        return {"n_units": 0, "n_embedded_spectra": 0, "n_alignment_pairs": 0, "backend": backend}

    all_meta: list[pd.DataFrame] = []
    emb_blocks: list[np.ndarray] = []
    spectra_lookup: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, float]] = {}
    used_model = backend
    n_units_with_ms2 = 0
    n_embedded_total = 0

    # Fast single-pass S3 inventory of already-embedded units when skip_existing=True
    existing_s3_embs: set[str] = set()
    if is_s3 and skip_existing:
        import boto3  # type: ignore[import-not-found]

        bkt, base_k = _parse_s3_uri(corpus_location)
        pfx = f"{base_k}/" if base_k else ""
        s3_cli = boto3.client("s3")
        for page in s3_cli.get_paginator("list_objects_v2").paginate(Bucket=bkt, Prefix=pfx):
            for obj in page.get("Contents", []):
                k = str(obj["Key"])
                if k.endswith("/ms2_embeddings.parquet") and "/_logs/" not in k:
                    existing_s3_embs.add(k.rsplit("/", 2)[-2])

    for idx, (unit_id, ms2_loc) in enumerate(units, start=1):
        study_id = unit_id.split("__", 1)[0]
        unit_work = wroot / unit_id
        unit_work.mkdir(parents=True, exist_ok=True)

        local_ms2 = (unit_work / "paired_ms2.parquet") if is_s3 else Path(ms2_loc)
        local_meta = (unit_work / "runs_metadata.parquet") if is_s3 else (local_ms2.parent / "runs_metadata.parquet")
        local_feat = (unit_work / "features.parquet") if is_s3 else (local_ms2.parent / "features.parquet")
        emb_s3_uri = f"{base}/{unit_id}/ms2_embeddings.parquet"
        emb_local = (unit_work / "ms2_embeddings.parquet") if is_s3 else (local_ms2.parent / "ms2_embeddings.parquet")
        has_cached_emb = skip_existing and (emb_local.exists() or (is_s3 and unit_id in existing_s3_embs))

        # Instant skip in embed_only mode without downloading or loading parquet into RAM!
        if embed_only and has_cached_emb:
            n_units_with_ms2 += 1
            continue

        edf: pd.DataFrame | None = None
        if has_cached_emb:
            if is_s3 and not emb_local.exists():
                s3_download_file(emb_s3_uri, emb_local)
            cand_edf = pd.read_parquet(emb_local)
            if not cand_edf.empty:
                mname = str(cand_edf["embed_model"].iloc[0])
                if backend != "dreams" or mname == "dreams":
                    edf = cand_edf
                    used_model = mname
                    if not embed_only:
                        print(f"[{idx}/{len(units)}] {unit_id}: reused {len(edf)} cached embeddings ({used_model})", flush=True)

        ms2_df: pd.DataFrame | None = None
        need_ms2_df = (edf is None) or (not embed_only and verify_mod_cosine)
        if need_ms2_df:
            if is_s3 and not local_ms2.exists():
                s3_download_file(ms2_loc, local_ms2)
            ms2_df = pd.read_parquet(local_ms2)
            if ms2_df.empty and edf is None:
                continue

        if edf is None:
            assert ms2_df is not None
            if is_s3:
                meta_uri = f"{base}/{unit_id}/runs_metadata.parquet"
                if not local_meta.exists() and s3_object_exists(meta_uri):
                    s3_download_file(meta_uri, local_meta)
            if max_spectra_per_unit > 0 and len(ms2_df) > max_spectra_per_unit:
                if is_s3 and not local_feat.exists():
                    feat_uri = f"{base}/{unit_id}/features.parquet"
                    if s3_object_exists(feat_uri):
                        s3_download_file(feat_uri, local_feat)
                n_orig = len(ms2_df)
                ms2_df = _select_top_ms2_rows(ms2_df, local_feat, max_spectra_per_unit)
                print(
                    f"[{idx}/{len(units)}] {unit_id}: selected top {len(ms2_df)}/{n_orig} high-DQS MS2 spectra",
                    flush=True,
                )

            pol = _infer_unit_polarity(unit_id, local_meta)
            edf, used_model = embed_paired_ms2_df(
                ms2_df,
                study_id=study_id,
                unit_id=unit_id,
                polarity=pol,
                backend=backend,
                batch_size=batch_size,
            )
            if edf.empty:
                continue

            edf.to_parquet(emb_local, index=False)
            if is_s3:
                s3_upload_file(emb_local, emb_s3_uri)
            print(f"[{idx}/{len(units)}] {unit_id}: embedded {len(edf)} MS2 spectra ({used_model})", flush=True)

        n_units_with_ms2 += 1
        n_embedded_total += len(edf)
        if not embed_only:
            # Store embeddings as contiguous float16 blocks (~2 KB/spectrum vs ~36 KB/spectrum as Python lists)
            emb_blocks.append(np.stack([np.asarray(v, dtype=np.float16) for v in edf["embedding"]], axis=0))
            all_meta.append(edf.drop(columns=["embedding"]))
            if verify_mod_cosine and ms2_df is not None and not ms2_df.empty:
                kept_fids = set(edf["feature_id"].astype(str))
                sub_ms2 = ms2_df[ms2_df["feature_id"].astype(str).isin(kept_fids)]
                for row in sub_ms2.itertuples(index=False):
                    mzs_r = getattr(row, "fragment_mzs", None)
                    ints_r = getattr(row, "fragment_intensities", None)
                    if mzs_r is not None and ints_r is not None:
                        spectra_lookup[(unit_id, str(row.feature_id))] = (
                            np.asarray(mzs_r, dtype=np.float64),
                            np.asarray(ints_r, dtype=np.float32),
                            float(row.precursor_mz),
                        )
        del edf, ms2_df

    if embed_only:
        return {
            "n_units": len(units),
            "n_units_with_ms2": n_units_with_ms2,
            "n_embedded_spectra": n_embedded_total,
            "shard": f"{shard_idx}/{num_shards}",
            "backend": used_model,
        }

    if not all_meta:
        return {"n_units": len(units), "n_embedded_spectra": 0, "n_alignment_pairs": 0, "backend": used_model}

    combined = pd.concat(all_meta, ignore_index=True)
    del all_meta
    emb_matrix_f16 = np.concatenate(emb_blocks, axis=0)
    del emb_blocks
    gc.collect()

    pairs_df = build_cross_study_alignment_pairs(
        combined,
        spectra_lookup if verify_mod_cosine else None,
        emb_matrix=emb_matrix_f16,
        precursor_tol_ppm=precursor_tol_ppm,
        min_embed_cosine=min_embed_cosine,
        min_mod_cosine=min_mod_cosine,
    )
    del emb_matrix_f16

    pairs_local = (wroot / "cross_study_alignment_pairs.parquet") if is_s3 else (Path(corpus_location) / "cross_study_alignment_pairs.parquet")
    pairs_df.to_parquet(pairs_local, index=False)
    pairs_out = f"{base}/cross_study_alignment_pairs.parquet" if is_s3 else str(pairs_local)
    if is_s3:
        s3_upload_file(pairs_local, pairs_out)

    return {
        "n_units": len(units),
        "n_units_with_ms2": n_units_with_ms2,
        "n_embedded_spectra": len(combined),
        "n_alignment_pairs": len(pairs_df),
        "n_distinct_studies": int(combined["study_id"].nunique()),
        "backend": used_model,
        "alignment_pairs_path": pairs_out,
    }
