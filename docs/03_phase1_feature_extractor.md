# ChromaFM Phase 1 — Automatic, Parameter-Free, Non-Gaussian Consensus LC-MS1 Feature Extractor

This document specifies how ChromaFM's Phase 1 LC-MS1 feature extractor (`src/chromafm/extractor/`) works end-to-end. It is designed from scratch to be **completely parameter-free** (no manual ppm, noise threshold, or peak-width settings), **shape-agnostic** (no Gaussian peak assumption), **cohort-consensus first** (no independent per-sample peak picking followed by ad-hoc gap filling), and **visually auditable** (`audit.html`).

---

## 1. End-to-End Architecture

```mermaid
flowchart LR
    A["Raw LC-HRMS Files<br/>(.mzML / .mzXML / .gz)"] --> B["1. Fast XML I/O &<br/>Auto-Centroiding<br/>(io.py)"]
    B --> C["2. Self-Calibrating<br/>Study Metrology<br/>(metrology.py)"]
    C --> D["3. m/z-First MassGrid &<br/>Nonlinear RT Warping<br/>(massgrid.py)"]
    D --> E["4. Non-Gaussian Consensus<br/>Integration & MCR-ALS<br/>(consensus.py + _kernels.py)"]
    E --> F["5. Isotope/Adduct Grouping<br/>& Paired DDA MS2 Link<br/>(grouping.py)"]
    F --> G["6. Outputs & Visual Audit<br/>(features.parquet, MZmine CSV,<br/>eic_patches.npz, audit.html)"]
```

Orchestrator: [`src/chromafm/extractor/pipeline.py`](../src/chromafm/extractor/pipeline.py) (`extract_study`, `extract_directory`).

---

## 2. Stage-by-Stage Technical Breakdown

### Stage 1: Streaming XML I/O, Auto-Centroiding & Role Inference (`io.py`)
- **Supported formats**: `.mzML`, `.mzML.gz`, `.mzXML`, `.mzXML.gz` (both zlib-compressed and uncompressed 32/64-bit IEEE arrays, big-endian network order for mzXML, optional `pynumpress` for MS-Numpress).
- **Compact CSR Representation (`MS1Run`)**: All MS1 scans in a run are packed into contiguous flat arrays (`mz: float64`, `intensity: float32`, `scan_offsets: int64`, `scan_rts_sec: float64`), minimizing Python object overhead and enabling multi-million-centroid reads in seconds (e.g., 6.07M centroids in 0.38s; 43.25M centroids in 7.4s).
- **Profile Auto-Centroiding**: When profile-mode spectra are encountered, a fast vectorized 3-point intensity-weighted centroider estimates the per-scan lower-30% baseline ripple floor and emits clean centroids automatically.
- **Metadata & Role Extraction**: Parses PSI-MS instrument model, analyzer (`orbitrap`, `qtof`, `timstof`, `fticr`), polarity (`positive`/`negative`), acquisition timestamp (for injection-order sorting), embedded DDA MS2 spectra (`MS2Spectrum`), and injection role (`biological`, `pooled_qc`, `dilution_qc` + factor, `blank`, `reference_standard`, `technical_replicate`).

---

### Stage 2: Self-Calibrating Study Metrology (`metrology.py`)
Every physical parameter is inferred directly from up to 10 representative non-blank runs (prioritizing Pooled QCs):

1. **Empirical Mass Error $\sigma_{m/z}(m/z)$ and Analyzer Scaling Exponent $\alpha$**:
   - Samples up to 250 consecutive MS1 scan pairs $(s, s+1)$ per run and matches the top-120 brightest centroids in scan $s$ to their nearest neighbor in scan $s+1$ requiring intensity coherence ($0.25 \le I_{s+1}/I_s \le 4.0$).
   - Estimates robust median and 95th-percentile consecutive-scan ppm differences, divided by the half-normal consecutive-difference factor ($0.6745\sqrt{2} \approx 0.9539$ for median, $\sqrt{2}$ for p95) to obtain single-scan $\sigma_{m/z}$ at $m/z = 400$.
   - Regresses $\log(\text{ppm})$ vs $\log(m/z / 400)$ on inliers to infer the analyzer scaling exponent $\alpha$ ($\approx 0.5$ Orbitrap, $\approx 0.0$ Q-TOF/timsTOF, $\approx 1.0$ FT-ICR):
     $$\sigma_{m/z}(m) = \sigma_{400} \cdot m \cdot 10^{-6} \cdot \left(\frac{m}{400}\right)^{\alpha}$$
   - Calibrated half-window tolerance combines $n_\sigma \cdot \sigma_{m/z}(m)$, $1.8 \cdot \text{p95}(m)$, and a 3.0 ppm / 0.8 mDa floor so ultra-sharp bright Orbitrap apices (0.5 ppm) do not shatter weak peak tails (3–5 ppm) into split tracks.
2. **Baseline Noise Floor ($\text{MAD}$)**:
   - Takes the lower 40% intensity tail per calibration run and computes $1.4826 \times \text{median}(|I - \tilde{I}|)$ (floored at $0.5 \tilde{I}$).
3. **Characteristic Chromatographic Peak Width ($\text{FWHM}_0$) & Scan Rate**:
   - Measures median MS1 scan rate $f_{\text{scan}}$ (Hz) from $\Delta t$ between scans.
   - Measures $\text{FWHM}_0$ (seconds) non-parametrically from half-maximum crossings of clean chromatographic traces across the gradient (never assumes Gaussian width).

---

### Stage 3: $m/z$-First MassGrid & Monotonic Nonlinear RT Warping (`massgrid.py`)
1. **Per-Run Mass Track Extraction (`extract_run_mass_tracks`)**:
   - Sorts all centroids in a run by ascending $m/z$ in $O(M \log M)$, cuts single-linkage clusters wherever $\Delta m/z > \text{tol}_{3.5\sigma}(m/z)$, and splits any wide chain via $O(K \log K)$ intensity-seeded `searchsorted` windowing.
   - Collapses duplicate same-scan centroids (summed intensity, intensity-weighted $m/z$) and requires at least $\text{clip}(\text{round}(0.65 \cdot \text{FWHM}_0 \cdot f_{\text{scan}}), 3, 6)$ scans.
2. **Cross-Run Cohort MassGrid (`build_mass_grid`)**:
   - Aligns per-run tracks across the entire cohort into `MassGridRow` objects (`consensus_mz`, mapping `run_idx -> RunMassTrack`) in parallel across CPU workers.
3. **Monotonic Nonlinear RT Warping (`fit_cohort_rt_warps`)**:
   - Selects stable landmark features present across the cohort, fits a strictly monotonic piecewise-cubic Hermite spline (`PchipInterpolator`) per run mapping raw RT $\to$ consensus aligned RT (with linear constant-shift boundary extrapolation and residual MAD tracking).
4. **2D Cohort EIC Tensor Materialization (`materialize_cohort_tensor_fast`)**:
   - Projects each `MassGridRow` onto a common aligned RT grid (`dt` calibrated to scan rate) using a Numba-compiled kernel (`materialize_run_track_jit`), producing a 2D matrix $X \in \mathbb{R}^{N \times T}$ alongside $m/z$ residuals (ppm) and dimensionless time $u = t / \text{FWHM}_0$.

---

### Stage 4: Non-Gaussian Consensus Peak Segmentation, Bounded Micro-Shift Integration & Shift-Invariant MCR-ALS (`consensus.py` + `_kernels.py`)

This is the core algorithmic engine that obeys both non-negotiable Phase 1 constraints: **no Gaussian peak shape assumption** and **true cohort consensus integration**.

1. **Despiking & Cohort Island Segmentation (`extract_features_from_tensor`)**:
   - Removes isolated 1-scan electronic spikes on non-blank runs.
   - Builds the cohort max-envelope $c_{\max}(t) = \max_{i \notin \text{blank}} X_{i,t}$ and subtracts a rolling 10th-percentile baseline (window $\approx 10\,\text{FWHM}_0$) on dense tracks (>25% non-zero scans).
   - Estimates local noise floor $\sigma_{\text{local}} = \max(\sigma_{\text{MAD}}, \text{MAD}_{\text{track}})$.
   - Segments contiguous signal islands above $2.5\,\sigma_{\text{local}}$ (bridging 1-scan dropouts), requiring peak height $\ge 4.5\,\sigma_{\text{local}}$, width $\ge 0.55\,\text{FWHM}_0$, and rejecting flat constant background bands and low-SNR single-run blips in cohorts with $\ge 4$ runs.
   - Pads each island by $0.60\,\text{FWHM}_0$ and subtracts a conservative per-sample linear edge baseline inside the window.

2. **Isolated Peaks — Rank-1 Non-Parametric Consensus Integration (`_integrate_isolated_peak` / `integrate_isolated_peak_jit`)**:
   - Fits a **shared non-parametric unimodal elution profile** $h(t) \ge 0$ ($\int h(t)\,dt = 1$) across all active samples while allowing each sample $i$ a **bounded local micro-shift** $\delta_i$ (compensating for residual post-warp RT jitter without distorting peak boundaries):
     $$X_i(t) \approx a_i \cdot h(t - \delta_i)$$
   - Alternating updates (Numba-compiled):
     1. **Micro-shift & area step**: searches bounded shifts $\delta_i$ via fast cross-correlation against $h(t)$ and computes exact optimal non-negative projection / area $a_i$.
     2. **Shape update step**: averages shift-aligned active samples weighted by intensity and applies **exact $O(L)$ Pool Adjacent Violators Algorithm (PAVA) unimodal non-negative projection** (`project_unimodal_jit`).
   - Because PAVA enforces *only* unimodality (monotonically rising to apex, monotonically falling after apex) and non-negativity, it models **severe HILIC tailing, fronting, overloading, and flat-top peaks with zero parametric bias**.
   - Boundaries $[t_{\text{start}}, t_{\text{end}}]$ are set at 1.5% of consensus profile apex height, guaranteeing identical relative integration windows across every replicate in the cohort.

3. **Co-Eluting Isomers & Hidden Shoulders — Shift-Invariant Unimodal MCR-ALS (`_deconvolve_mcr_als` / `mcr_als_k2_jit`)**:
   - Triggered whenever (a) Savitzky-Golay smoothed representative profile has $\ge 2$ valleys/peaks (shallow-valley pruned at ratio $\le 0.88$), OR (b) an SVD rank-2 hidden-shoulder detector (`_detect_hidden_shoulder_svd`) detects a significant 2nd singular component on a clean high-SNR wide island ($\text{SNR} \ge 12$, width $\ge 2.2\,\text{FWHM}_0$).
   - Factorizes the window tensor $X_{\text{win}} \in \mathbb{R}^{N \times L}$ into $K$ non-negative unimodal consensus profiles $H \in \mathbb{R}^{K \times L}$ and per-sample areas $W \in \mathbb{R}^{N \times K}$ with bounded per-sample shifts $\delta_{ik}$:
     $$X_{i}(t) \approx \sum_{k=1}^{K} W_{ik} \, h_k(t - \delta_{ik})$$
   - For $K = 2$ (the vast majority of co-eluting isomer pairs), uses a **closed-form vectorized 2-component NNLS solver compiled in Numba** (`mcr_als_k2_jit`) rather than iterative SciPy NNLS, yielding an order-of-magnitude speedup.
   - Each component profile $h_k$ is projected onto the non-negative unimodal cone via PAVA and normalized to unit area every iteration.

4. **Analytical Quality Metrics & Phase 2 EIC Patches**:
   - **USP Asymmetry Factor**: $A_s = b / a$ measured at 10% of consensus peak height.
   - **Data Quality Score ($\text{DQS} \in [0, 1]$)**:
     $$\text{DQS} = 0.35\,s_{\text{coherence}} + 0.30\,s_{\text{SNR}} + 0.15\,s_{m/z} + 0.12\,s_{\text{scans}} + 0.08\,s_{\text{rep}}$$
     combining median raw-vs-unimodal cosine coherence (calibrated over $[0.5, 1.0]$), sigmoid log-SNR, $m/z$ stability within $3.5\sigma$, active scan count, and multi-sample presence.
   - **32-Point EIC Patches**: Resamples each sample's micro-shifted integration window onto a fixed 32-point array (`eic_patches.npz`) for direct input into ChromaFM Phase 2.

---

### Stage 5: $O(N \log N)$ Isotope/Adduct Grouping & Paired DDA MS2 Linking (`grouping.py`)
- **khipu-Style Degeneracy Grouping (`group_degenerate_features`)**:
  - Sorts features by $m/z$ and queries exact $^{13}\text{C}$ isotope steps ($+1.003355\text{ Da}$, $+2.006710\text{ Da}$, $+0.501677\text{ Da}$ for $z=2$) and polarity-specific ESI adducts (`[M+H]+`, `[M+NH4]+`, `[M+Na]+`, `[M+K]+`, `[M+H-H2O]+`, `[M+ACN+H]+` in positive mode; `[M-H]-`, `[M-H-H2O]-`, `[M+Cl]-`, `[M+HCOO]-`, `[M+CH3COO]-`, `[M+Na-2H]-` in negative mode) using vectorized `np.searchsorted`.
  - Requires RT agreement ($\le \max(0.55\,\text{FWHM}_0, 1.5\text{ s})$), consensus elution profile Pearson correlation $\ge 0.75$, and cross-sample abundance correlation $\ge 0.70$ (when $N \ge 4$).
  - Merges linked features via disjoint-set union into `PseudospectrumGroup` objects with inferred neutral mass, adduct votes, and empirical $M+1/M$ ratios.
- **Paired DDA MS2 Linking (`link_paired_ms2`)**:
  - Matches embedded DDA MS2 scans from the raw files to consensus MS1 features by calibrated precursor $m/z$ tolerance and warped RT window $[t_{\text{start}}, t_{\text{end}}]$, selecting the highest-intensity/closest-to-apex MS2 spectrum per feature (`paired_ms2.parquet`) for Phase 2 `DreaMS` pretraining & cross-study ground-truth evaluation.

---

### Stage 6: Standard Outputs & Interactive Visual Audit (`diagnostics.py`)
Every extraction writes a self-contained directory containing:
- `features.parquet` — full feature table (m/z, RT, DQS, asymmetry, SNR, $m/z$ stability, `group_id`, `adduct`, `is_deconvolved`, per-sample areas & heights).
- `features_mzmine.csv` — MZmine 4-compatible CSV table for downstream compatibility.
- `eic_patches.npz` — compressed `(F, N, 32)` EIC shape patches for Phase 2.
- `paired_ms2.parquet` — linked DDA MS2 spectra (training/eval only).
- `runs_metadata.parquet` & `summary.json` — metrology, QC/dilution metrics, and stage timings.
- `audit.html` — standalone interactive HTML diagnostic report rendering cohort EIC overlays, consensus boundaries, and MCR-ALS deconvolved curves so analytical chemists can visually verify peak integration directly.
