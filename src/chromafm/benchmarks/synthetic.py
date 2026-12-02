"""Physics-based synthetic LC-MS1 cohort generator with ground-truth non-Gaussian & co-eluting peaks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np
from scipy.special import erfc

from chromafm.corpus.schema import InjectionRole
from chromafm.extractor.grouping import C13_MASS_DIFF
from chromafm.extractor.io import MS1Run, MS2Spectrum

_trapezoid = getattr(np, "trapezoid", getattr(np, "trapz", None))


@dataclass
class SyntheticFeatureTruth:
    """Ground-truth definition of one simulated analyte peak across a synthetic cohort."""

    name: str
    mz: float
    apex_rt_sec: float
    shape_kind: str  # "gaussian" | "hilic_tailing" | "fronting_overload" | "coeluting_isomer"
    true_areas: np.ndarray  # shape (N_runs,)
    expected_asymmetry_gt_1: bool = False
    is_coeluting: bool = False


@dataclass
class SyntheticCohort:
    """Complete simulated LC-MS1 study with known ground truth for benchmarking."""

    runs: list[MS1Run]
    truths: list[SyntheticFeatureTruth]
    true_fwhm_sec: float
    true_sigma_ppm_400: float
    true_scaling_exponent: float


def _emg_profile(t: np.ndarray, mu: float, sigma: float, tau: float) -> np.ndarray:
    """Unit-area Exponentially Modified Gaussian (tau > 0 = HILIC tailing, tau < 0 = fronting)."""
    if abs(tau) < 1e-4:
        prof = np.exp(-0.5 * ((t - mu) / sigma) ** 2)
        area = float(_trapezoid(prof, t))
        return prof / max(area, 1e-12)

    sign = 1.0 if tau > 0 else -1.0
    tau_abs = abs(tau)
    x = sign * (t - mu)
    lam = 1.0 / tau_abs
    arg_exp = np.clip(0.5 * lam * (2.0 * 0.0 + lam * sigma * sigma - 2.0 * x), -60.0, 60.0)
    arg_erfc = (lam * sigma * sigma - x) / (np.sqrt(2.0) * sigma)
    prof = 0.5 * lam * np.exp(arg_exp) * erfc(arg_erfc)
    prof = np.where(np.isfinite(prof) & (prof > 0.0), prof, 0.0)
    area = float(_trapezoid(prof, t))
    return prof / max(area, 1e-12)


def generate_synthetic_cohort(
    *,
    n_bio: int = 6,
    n_qc: int = 4,
    dilution_factors: tuple[float, ...] = (1.0, 0.5, 0.25, 0.125),
    n_blank: int = 2,
    n_background_peaks: int = 12,
    analyzer: str = "orbitrap",
    sigma_ppm_400: float = 2.0,
    scan_rate_hz: float = 2.5,
    rt_max_sec: float = 240.0,
    max_nonlinear_drift_sec: float = 6.0,
    local_jitter_sec: float = 0.8,
    noise_sigma: float = 60.0,
    intensity_scale: float = 1.0,
    seed: int = 42,
) -> SyntheticCohort:
    """Generate a challenging multi-role LC-MS1 cohort with tailing, fronting, isomers, isotopes & MS2."""
    rng = np.random.default_rng(seed)
    noise_sigma = noise_sigma * intensity_scale
    scaling_exp = 0.5 if analyzer == "orbitrap" else 0.0
    inst_model = "Orbitrap Exploris 480" if analyzer == "orbitrap" else "Agilent 6545 Q-TOF"

    # Build run list: Bio + Pooled QCs + Dilution QCs + Blanks
    run_specs: list[tuple[str, InjectionRole, float | None]] = []
    for i in range(n_bio):
        run_specs.append((f"Bio_{i + 1:02d}", InjectionRole.BIOLOGICAL, None))
    for i in range(n_qc):
        run_specs.append((f"PooledQC_{i + 1:02d}", InjectionRole.POOLED_QC, None))
    for df in dilution_factors:
        pct = int(round(df * 100))
        run_specs.append((f"QC_dil_{pct}pct", InjectionRole.DILUTION_QC, df))
    for i in range(n_blank):
        run_specs.append((f"Blank_{i + 1:02d}", InjectionRole.BLANK, None))

    n_runs = len(run_specs)
    dt = 1.0 / scan_rate_hz
    base_rts = np.arange(0.0, rt_max_sec + 1e-9, dt, dtype=np.float64)
    n_scans = base_rts.size

    # Define ground-truth analytes covering every hard analytical chemistry edge case.
    # (name, mz, rt, shape_kind, sigma, tau, base_area, is_coeluting)
    specs: list[tuple[str, float, float, str, float, float, float, bool]] = [
        # 1. Severely tailing HILIC peaks (As > 2.2)
        ("HILIC_tail_1", 175.11895, 55.0, "hilic_tailing", 1.1, 3.2, 85_000.0, False),
        ("HILIC_tail_2", 312.15420, 125.0, "hilic_tailing", 1.2, 3.8, 120_000.0, False),
        ("HILIC_tail_3", 524.37110, 185.0, "hilic_tailing", 1.3, 3.0, 95_000.0, False),
        # 2. Fronting / overloaded shark-fin peaks (As < 0.65)
        ("Fronting_1", 248.09120, 92.0, "fronting_overload", 1.1, -2.8, 110_000.0, False),
        # 3. Partially co-eluting isomer pair at identical m/z (1.4 FWHM separation, varying bio ratios!)
        ("Isomer_A", 381.20150, 150.0, "coeluting_isomer", 1.4, 1.5, 90_000.0, True),
        ("Isomer_B", 381.20150, 157.5, "coeluting_isomer", 1.4, 1.5, 80_000.0, True),
        # 4. Pair with 13C isotope and [M+Na]+ adduct at same RT (for grouping test!)
        ("Metab_M", 415.21180, 108.0, "gaussian", 1.6, 0.4, 140_000.0, False),
        ("Metab_M13C", 415.21180 + C13_MASS_DIFF, 108.0, "gaussian", 1.6, 0.4, 140_000.0 * 0.22, False),
        ("Metab_MNa", 415.21180 + 21.981942, 108.0, "gaussian", 1.6, 0.4, 140_000.0 * 0.30, False),
    ]

    # Add well-spaced endogenous landmark peaks spanning m/z 130..950 and RT 20..220s.
    landmark_mzs = np.linspace(135.065, 920.540, n_background_peaks)
    landmark_rts = np.linspace(22.0, rt_max_sec - 22.0, n_background_peaks)
    for k in range(n_background_peaks):
        specs.append(
            (
                f"Endog_{k + 1:02d}",
                float(landmark_mzs[k]),
                float(landmark_rts[k]),
                "gaussian",
                1.5,
                0.5,
                float(rng.uniform(45_000.0, 150_000.0)),
                False,
            )
        )

    # Generate true per-run concentration multipliers.
    truths: list[SyntheticFeatureTruth] = []
    # Link isotope & adduct to Metab_M's exact biological concentration trajectory.
    bio_shared_metab = rng.uniform(0.5, 1.8, size=n_bio)

    for name, mz, rt0, shape_kind, sigma, tau, base_area, is_coel in specs:
        base_area_scaled = base_area * intensity_scale
        areas = np.zeros(n_runs, dtype=np.float64)
        for r_idx, (_, role, df) in enumerate(run_specs):
            if role == InjectionRole.BLANK:
                areas[r_idx] = 0.0
            elif role == InjectionRole.POOLED_QC:
                # True biological concentration is constant; add 2% realistic injection variance.
                areas[r_idx] = base_area_scaled * float(rng.normal(1.0, 0.02))
            elif role == InjectionRole.DILUTION_QC:
                assert df is not None
                areas[r_idx] = base_area_scaled * df * float(rng.normal(1.0, 0.015))
            else:
                if name.startswith("Metab_"):
                    mult = float(bio_shared_metab[r_idx])
                elif name == "Isomer_A":
                    mult = float(0.4 + 1.4 * (r_idx / max(n_bio - 1, 1)))
                elif name == "Isomer_B":
                    mult = float(1.7 - 1.3 * (r_idx / max(n_bio - 1, 1)))
                else:
                    mult = float(rng.uniform(0.4, 2.0))
                areas[r_idx] = base_area_scaled * mult

        # Compute exact true apex RT of the EMG curve (tailing shifts apex slightly right of mu).
        fine_t = np.linspace(max(0.0, rt0 - 15.0), min(rt_max_sec, rt0 + 25.0), 400)
        fine_p = _emg_profile(fine_t, rt0, sigma, tau)
        true_apex = float(fine_t[int(np.argmax(fine_p))])

        truths.append(
            SyntheticFeatureTruth(
                name=name,
                mz=mz,
                apex_rt_sec=true_apex,
                shape_kind=shape_kind,
                true_areas=areas,
                expected_asymmetry_gt_1=(tau > 1.5),
                is_coeluting=is_coel,
            )
        )

    # Generate smooth per-run nonlinear RT distortion: raw_rt = true_rt + drift(true_rt).
    run_drifts_a = rng.uniform(-max_nonlinear_drift_sec * 0.6, max_nonlinear_drift_sec * 0.6, size=n_runs)
    run_drifts_b = rng.uniform(-max_nonlinear_drift_sec * 0.4, max_nonlinear_drift_sec * 0.4, size=n_runs)
    # Center mean drift across runs near 0 so consensus RT aligns with true RT.
    run_drifts_a -= np.mean(run_drifts_a)
    run_drifts_b -= np.mean(run_drifts_b)

    t_start_base = datetime(2026, 1, 15, 9, 0, 0, tzinfo=UTC)
    runs: list[MS1Run] = []

    for r_idx, (run_id, role, df) in enumerate(run_specs):
        scan_mzs: list[list[float]] = [[] for _ in range(n_scans)]
        scan_ints: list[list[float]] = [[] for _ in range(n_scans)]
        ms2_list: list[MS2Spectrum] = []

        drift_a = float(run_drifts_a[r_idx])
        drift_b = float(run_drifts_b[r_idx])

        def _drift_fn(t_true: float, da: float = drift_a, db: float = drift_b) -> float:
            u = t_true / rt_max_sec
            return float(da * np.sin(np.pi * u) + db * (u - 0.5))

        for feat_idx, (name, mz, rt0, _, sigma, tau, _, _) in enumerate(specs):
            area = float(truths[feat_idx].true_areas[r_idx])
            if area <= 0.0:
                continue

            # Apply nonlinear global drift + bounded local per-feature micro-jitter.
            jitter = float(rng.uniform(-local_jitter_sec, local_jitter_sec))
            shifted_mu = rt0 + _drift_fn(rt0) + jitter

            # Evaluate profile on scans within window around shifted_mu.
            lo_s = max(0, int(np.searchsorted(base_rts, shifted_mu - 6.0 * sigma - 4.0 * abs(tau))))
            hi_s = min(n_scans, int(np.searchsorted(base_rts, shifted_mu + 6.0 * sigma + 5.0 * abs(tau))) + 1)
            if hi_s <= lo_s:
                continue

            t_sub = base_rts[lo_s:hi_s]
            prof = _emg_profile(t_sub, shifted_mu, sigma, tau)
            sig_vals = area * prof
            # Multiplicative shot noise (~1.5%) + additive electronic noise
            sig_vals = sig_vals * rng.normal(1.0, 0.015, size=sig_vals.size) + np.abs(
                rng.normal(0.0, noise_sigma * 0.4, size=sig_vals.size)
            )

            sig_ppm = sigma_ppm_400 * (mz / 400.0) ** scaling_exp
            sig_da = (sig_ppm * 1e-6) * mz

            for local_i, s_idx in enumerate(range(lo_s, hi_s)):
                val = float(sig_vals[local_i])
                if val > 1.2 * noise_sigma:
                    obs_mz = mz + float(rng.normal(0.0, sig_da))
                    scan_mzs[s_idx].append(obs_mz)
                    scan_ints[s_idx].append(val)

            # Attach a realistic paired DDA MS2 spectrum near the apex for Metab_M in QC runs.
            if name == "Metab_M" and role == InjectionRole.POOLED_QC:
                ms2_rt = truths[feat_idx].apex_rt_sec + _drift_fn(truths[feat_idx].apex_rt_sec) + jitter
                ms2_list.append(
                    MS2Spectrum(
                        scan_idx=int(np.searchsorted(base_rts, ms2_rt)),
                        rt_sec=float(ms2_rt),
                        precursor_mz=float(mz + rng.normal(0.0, sig_da)),
                        mz=np.array([105.0335, 183.0804, 297.1485, 397.2012], dtype=np.float64),
                        intensity=np.array([4200.0, 15800.0, 9400.0, 3100.0], dtype=np.float32),
                        collision_energy=30.0,
                    )
                )

        # Sprinkle low-intensity random background noise centroids & isolated 1-scan spikes.
        for s_idx in range(n_scans):
            n_noise = int(rng.integers(3, 8))
            n_mzs = rng.uniform(100.0, 980.0, size=n_noise)
            n_ints = np.abs(rng.normal(noise_sigma, noise_sigma * 0.4, size=n_noise)) + 15.0
            scan_mzs[s_idx].extend(n_mzs.tolist())
            scan_ints[s_idx].extend(n_ints.tolist())

        # Pack into CSR arrays sorted by m/z within each scan.
        offsets = np.zeros(n_scans + 1, dtype=np.int64)
        mz_chunks: list[np.ndarray] = []
        int_chunks: list[np.ndarray] = []
        for s_idx in range(n_scans):
            m_arr = np.asarray(scan_mzs[s_idx], dtype=np.float64)
            i_arr = np.asarray(scan_ints[s_idx], dtype=np.float32)
            if m_arr.size > 1:
                order = np.argsort(m_arr)
                m_arr = m_arr[order]
                i_arr = i_arr[order]
            mz_chunks.append(m_arr)
            int_chunks.append(i_arr)
            offsets[s_idx + 1] = offsets[s_idx] + m_arr.size

        runs.append(
            MS1Run(
                run_id=run_id,
                scan_rts_sec=base_rts.copy(),
                scan_offsets=offsets,
                mz=np.concatenate(mz_chunks),
                intensity=np.concatenate(int_chunks),
                polarity="positive",
                instrument_model=inst_model,
                mass_analyzer=analyzer,
                start_timestamp=t_start_base + timedelta(minutes=15 * r_idx),
                injection_order=r_idx,
                role=role,
                dilution_factor=df,
                ms2_spectra=ms2_list,
            )
        )

    # Approximate median FWHM of the standard Gaussian/slightly-tailing landmarks (~2.355 * 1.5 ~ 3.8s).
    return SyntheticCohort(
        runs=runs,
        truths=truths,
        true_fwhm_sec=3.8,
        true_sigma_ppm_400=sigma_ppm_400,
        true_scaling_exponent=scaling_exp,
    )
