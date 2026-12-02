"""Self-calibrating instrument metrology estimated directly from raw centroided mzML scans.

Eliminates manual ppm, noise-threshold, and peak-width parameters by inferring:
  1. Empirical mass error sigma_mz(m/z, I) from persistent ions & 13C isotope pairs.
  2. Local baseline noise floor via Median Absolute Deviation (MAD).
  3. Characteristic chromatographic width FWHM_0(t) across the gradient.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class StudyMetrology:
    """Data-driven physical parameters automatically inferred for one study/assay."""

    mass_error_ppm_median: float
    mass_error_ppm_p95: float
    noise_floor_mad: float
    median_fwhm_sec: float
    scan_rate_hz: float
    analyzer_scaling_exponent: float  # ~0.5 for Orbitrap, ~0.0 for TOF

    def expected_mz_sigma_da(self, mz: np.ndarray | float) -> np.ndarray | float:
        """Return expected 1-sigma mass tolerance in Daltons at a given m/z."""
        base_da = (self.mass_error_ppm_median * 1e-6) * mz
        return base_da * (np.asarray(mz) / 400.0) ** self.analyzer_scaling_exponent
