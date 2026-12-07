# ChromaFM Phase 1 — Beginner-Friendly Step-by-Step Guide to the Feature Extractor

> **Companion to:** [`03_phase1_feature_extractor.md`](03_phase1_feature_extractor.md)  
> **Codebase location:** `src/chromafm/extractor/` (orchestrated by [`pipeline.py`](../src/chromafm/extractor/pipeline.py))  
> **Goal of this guide:** Explain *every single technical detail, formula, and design decision* of ChromaFM Phase 1 in plain English—spelling out every acronym and walking through the pipeline step by step from raw instrument files to a clean metabolite spreadsheet.

---

## 0. The 60-Second Big Picture: What Problem Does Phase 1 Solve?

Imagine you collect blood plasma from 24 patients and want a simple spreadsheet where:
- **Rows** = metabolites (small molecules like glucose, caffeine, amino acids, lipids),
- **Columns** = samples (Patient 1, Patient 2, ..., Quality Control 1, ...),
- **Cells** = *how much* of each metabolite is in each sample.

An **LC-MS** (**Liquid Chromatography–Mass Spectrometry**) instrument does **not** give you that spreadsheet. Instead, for every single sample you inject, it runs a two-stage physical separation:

1. **Liquid Chromatography (LC — the "race track")**:  
   Your liquid blood extract is pumped through a long chemical column. Different molecules stick to the column differently, so they exit at different times—like runners crossing a finish line at different seconds. The exact second a molecule exits is its **Retention Time (RT)**.
2. **Mass Spectrometry (MS — the "high-speed scale")**:  
   Every fraction of a second (e.g., 2–5 times per second), the machine vaporizes and electrically charges whatever molecules are exiting *right now*, and weighs them. Each snapshot is called a **scan**, and it records a list of `(weight, brightness)` pairs:
   - **Weight** = **mass-to-charge ratio (`m/z`)**, measured in Daltons (Da).
   - **Brightness** = **intensity** (roughly proportional to how many ions of that weight hit the detector during that snapshot).

So **one raw sample file** is a giant 3D cloud of millions of `(time, m/z, intensity)` dots—and a **study (cohort)** is 10 to 1,000 of those raw files!

```mermaid
flowchart LR
    A["Raw Instrument Files<br/>24 files x millions of<br/>(time, m/z, intensity) dots"] --> B["Phase 1 Feature Extractor<br/>(6 automatic stages,<br/>zero manual knobs)"]
    B --> C["Clean Study Table<br/>Rows = Molecules<br/>Cols = Samples<br/>Cells = Peak Areas"]
```

### Why Classical Tools Struggle (and ChromaFM's 3 Rules)
Classical software (`MZmine`, `XCMS`, `asari`, `MassCube`) usually asks the chemist to hand-tune instrument settings (mass tolerance in `ppm`, noise cutoff, expected peak width), detects peaks **independently in each sample** (which causes missing values that have to be patched later with messy "gap-filling"), or assumes peaks look like symmetric Gaussian bell curves.

ChromaFM Phase 1 was built from scratch around **3 strict rules**:
1. **Zero manual parameters**: Measure the instrument's mass accuracy, electronic noise floor, and typical peak width *directly from each study's raw data*.
2. **No Gaussian bell-curve assumption**: Real chromatography peaks—especially on **HILIC** columns—often lean, tail, front, or flatten at the top. ChromaFM learns the real peak shape directly from the data.
3. **True cohort consensus**: Align all samples *first* into a shared 2D time-by-sample picture, learn one shared peak shape across the cohort, and measure every sample with the exact same relative boundaries.

---

## 1. Plain-English Acronym & Jargon Cheat Sheet

Keep this table handy—every single term below appears in the 6 stages:

| Acronym / Term | Full Name | Plain-English Meaning |
| :--- | :--- | :--- |
| **LC-MS1 / LC-HRMS** | Liquid Chromatography – High-Resolution Mass Spectrometry (Level 1) | Measuring intact (unbroken) molecules as they exit the LC column, with very high mass precision. |
| **DDA MS2** | Data-Dependent Acquisition Tandem Mass Spectrometry (Level 2) | While scanning intact molecules (MS1), the machine occasionally grabs a bright ion, smashes it into fragments, and weighs the pieces (MS2)—like a molecular fingerprint. ChromaFM links these during Phase 1 for Phase 2 training, **never** requiring them at inference. |
| **m/z** | Mass-to-charge ratio | Effectively a molecule's weight (in Daltons, Da) divided by its electric charge $z$ (usually $z = 1$). |
| **ppm** | Parts per million | Relative mass error: $1\text{ ppm}$ at $m/z = 500$ means an error of $500 \times 10^{-6} = 0.0005\text{ Da}$. (At $1\text{ mDa} = 0.001\text{ Da}$.) |
| **RT** | Retention Time | The clock time (in seconds) when a molecule exits the chromatography column. |
| **EIC** | Extracted Ion Chromatogram | A 1D curve of **intensity vs. time** for one narrow slice of `m/z`. A real molecule looks like a hill ("peak") on this curve. |
| **Centroid vs. Profile** | Two ways raw MS scans are stored | **Profile** stores the full bumpy raw electrical curve around every mass spike; **Centroid** reduces each spike to a single clean `(m/z, intensity)` stick. |
| **CSR** | Compressed Sparse Row | A memory-efficient flat-array format storing all scans back-to-back in one giant array plus an index of where each scan starts. |
| **Orbitrap / Q-TOF / timsTOF / FT-ICR** | Types of mass analyzers | Different physical machines that weigh ions differently (their mass error grows at different rates as `m/z` increases). |
| **RP-C18 vs. HILIC** | Reversed-Phase C18 vs. Hydrophilic Interaction Liquid Chromatography | Two common column chemistries: RP-C18 separates oily/non-polar molecules (usually neat peaks); HILIC separates watery/polar molecules (notoriously prone to asymmetric tailing peaks). |
| **MAD** | Median Absolute Deviation | A outlier-proof measure of noise spread: $\text{MAD} = 1.4826 \times \text{median}(\|x - \text{median}(x)\|)$. |
| **FWHM₀** | Full Width at Half Maximum (characteristic) | How wide a typical chromatographic peak is (in seconds) measured halfway up its height. |
| **SNR** | Signal-to-Noise Ratio | Peak height divided by local noise level ($\sigma_{\text{local}}$). Higher = cleaner signal. |
| **PAVA** | Pool Adjacent Violators Algorithm | A fast, exact mathematical algorithm that turns any noisy curve into the closest **unimodal** curve (strictly rising up to one peak, then strictly falling)—with *zero* Gaussian bell-curve assumption. |
| **MCR-ALS** | Multivariate Curve Resolution – Alternating Least Squares | A mathematical unmixing method that splits a single messy lump containing $K$ overlapping molecules into $K$ clean separate peaks. |
| **SVD / NNLS** | Singular Value Decomposition / Non-Negative Least Squares | Linear-algebra tools: SVD checks if a peak lump secretly hides 2 overlapping shapes; NNLS finds the best *non-negative* amounts of each shape (because molecule concentrations cannot be negative!). |
| **USP Asymmetry ($A_s$)** | United States Pharmacopeia Asymmetry Factor | Measures how lopsided a peak is at 10% height: $A_s = b/a$ (right half-width / left half-width). $1.0$ = symmetric, $> 1.0$ = tailing, $< 1.0$ = fronting. |
| **DQS** | Data Quality Score (`0.0` to `1.0`) | ChromaFM's composite quality score rating how clean, reproducible, and trustworthy each extracted feature is. |
| **ESI Adduct / $^{13}\text{C}$ Isotope** | Electrospray Ionization forms & natural heavy carbon | One real molecule often produces *multiple* ions in the machine—e.g. picking up $\text{H}^+$ (`[M+H]+`), $\text{Na}^+$ (`[M+Na]+`), or containing a naturally occurring heavy carbon atom ($^{13}\text{C}$, $+1.003355\text{ Da}$). |
| **Pooled QC** | Pooled Quality Control sample | A single master mixture created by pooling tiny drops from *every* real sample in the study, injected repeatedly throughout the run to monitor instrument drift. |

---

## 2. The 6-Stage Pipeline, Step by Step

```mermaid
flowchart TD
    S1["Stage 1: Read Raw Files & Auto-Centroid (io.py)<br/>Open .mzML/.mzXML -> flat arrays + metadata + roles"]
    S2["Stage 2: Self-Calibrate Study Metrology (metrology.py)<br/>Measure exact mass error, noise floor, peak width from data"]
    S3["Stage 3: MassGrid & RT Warping (massgrid.py)<br/>Group dots by weight -> fix time drift -> build 2D (Samples x Time) images"]
    S4["Stage 4: Consensus Integration & Unmixing (consensus.py + _kernels.py)<br/>Find hills -> learn shared non-Gaussian shape -> split overlapping isomers"]
    S5["Stage 5: Isotope/Adduct Grouping & MS2 Linking (grouping.py)<br/>Merge sibling ions of the same molecule + attach DDA MS2 fingerprints"]
    S6["Stage 6: Save Tables & Interactive Audit (diagnostics.py)<br/>Write Parquet, MZmine CSV, 32-pt EIC patches, and audit.html"]
    S1 --> S2 --> S3 --> S4 --> S5 --> S6
```

---

### Stage 1: Streaming File Reading, Auto-Centroiding & Role Detection (`io.py`)

#### What goes in
A folder of raw instrument files (`.mzML`, `.mzXML`, or gzipped `.mzML.gz` / `.mzXML.gz`).

#### Why we need this step
Raw XML instrument files can contain **40+ million data points** across a study. Loading each dot as a Python object would eat gigabytes of RAM and take minutes. Also, some files arrive in raw "profile" mode (wide wavy humps around every mass) instead of clean "centroid" sticks, and we need to know *which* files are real patients vs. Pooled QCs vs. empty solvent blanks.

#### Step-by-step inside Stage 1
1. **Fast binary decoding into flat CSR arrays (`MS1Run`)**:
   - Handles both compressed (`zlib` or MS-Numpress via `pynumpress`) and uncompressed 32-bit/64-bit IEEE binary arrays (including big-endian byte order used by older `.mzXML` files).
   - Instead of storing a Python list of thousands of separate scan objects, all scans in a file are concatenated into **four flat NumPy arrays**:
     - `mz` (`float64`): all ion weights back-to-back,
     - `intensity` (`float32`): all ion brightnesses back-to-back,
     - `scan_offsets` (`int64`): start/end index of each scan inside `mz`/`intensity`,
     - `scan_rts_sec` (`float64`): exact timestamp (in seconds) of each scan.
   - *Result*: Reads **6.07 million centroids in `0.38 s`**, and **43.25 million centroids in `7.4 s`**.
2. **Automatic Profile-to-Centroid Conversion**:
   - If a scan is stored in profile mode (continuous electrical waves), ChromaFM estimates the scan's baseline ripple from its lowest 30% of intensities, detects local maxima, and computes a fast vectorized **3-point intensity-weighted center** around each apex—emitting clean centroid sticks automatically.
3. **Header Metadata & Injection Role Parsing**:
   - Reads the **PSI-MS** (Proteomics Standards Initiative Mass Spectrometry) XML header to identify the instrument model, mass analyzer (`orbitrap`, `qtof`, `timstof`, `fticr`), polarity (`positive` or `negative` charge mode), and exact acquisition clock timestamp (so we know the true **injection order**).
   - Extracts any embedded **DDA MS2** fragmentation scans (`MS2Spectrum`) and keeps them on the side for Stage 5.
   - Automatically guesses each file's **injection role** from its filename/metadata:
     - `dilution_qc` (plus its numeric dilution factor like `0.5` or `0.1`),
     - `reference_standard` (synthetic cocktails like `NIST`, `SRM1950`, `QC_6mix`, `SST`, `calibrant`),
     - `blank` (solvent/process blanks like `MeOH`, `H2O`, `blk`),
     - `pooled_qc` (true pooled biological QC replicates),
     - `technical_replicate`, or
     - `biological` (normal study sample).

---

### Stage 2: Self-Calibrating Study Metrology (`metrology.py`)

#### What goes in
Up to **10 representative non-blank runs** from Stage 1 (prioritizing Pooled QCs if available, because they are rich, clean mixtures of every molecule in the study).

#### Why we need this step
Every lab's instrument is different:
- An **Orbitrap** might jitter by `0.5 ppm`, while an older **Q-TOF** jitters by `5 ppm`.
- A fast 5-minute LC gradient has `2-second` wide peaks, while a 30-minute gradient has `15-second` wide peaks.
- One machine's electronic noise floor is `50` counts, while another's is `50,000` counts.

Asking users to guess these numbers causes huge errors. ChromaFM measures **all three physical constants** directly from the raw data:

#### Step-by-step inside Stage 2
1. **Measure Mass Error $\sigma_{m/z}(m/z)$ and Analyzer Scaling Exponent $\alpha$**:
   - *Intuition*: If the same bright molecule is present in scan $s$ and scan $s+1$ (half a second later), its *true* mass didn't change—so any tiny difference between $m/z_s$ and $m/z_{s+1}$ is pure instrument measurement jitter!
   - ChromaFM samples up to **250 consecutive scan pairs** $(s, s+1)$ per calibration run and matches the **top-120 brightest ions** in scan $s$ to their nearest mass neighbor in scan $s+1$, requiring consistent brightness ($0.25 \le I_{s+1}/I_s \le 4.0$) so we don't accidentally match two unrelated ions.
   - Because subtracting two independent noisy measurements multiplies the error by $\sqrt{2}$ (and the median of a half-normal distribution is $0.6745\,\sigma$), ChromaFM divides the median consecutive `ppm` difference by $0.6745\sqrt{2} \approx 0.9539$ (and the 95th percentile `p95` by $\sqrt{2}$) to get the true single-scan mass standard deviation $\sigma_{400}$ at reference mass $m/z = 400$.
   - *How mass error changes with weight ($\alpha$)*: On different instruments, mass precision scales with weight differently ($\alpha \approx 0.0$ for Q-TOF/timsTOF, $\approx 0.5$ for Orbitrap, $\approx 1.0$ for FT-ICR). ChromaFM fits a line to $\log(\text{ppm})$ vs. $\log(m/z / 400)$ on the clean inliers to learn $\alpha$ directly, giving an exact mass-error curve for *any* weight $m$:
     $$\sigma_{m/z}(m) = \sigma_{400} \cdot m \cdot 10^{-6} \cdot \left(\frac{m}{400}\right)^{\alpha}$$
   - *Why the safety floor matters*: At the bright top of an Orbitrap peak, mass jitter can be ultra-tiny (`0.5 ppm`), while down in the faint tails of the same peak, jitter widens to `3–5 ppm`. ChromaFM therefore combines $n_\sigma \cdot \sigma_{m/z}(m)$, $1.8 \cdot \text{p95}(m)$, and a **`3.0 ppm` / `0.8 mDa` floor** so faint peak edges never break apart into fragmented mini-tracks.
2. **Measure Electronic Baseline Noise Floor ($\sigma_{\text{MAD}}$)**:
   - Takes the faintest **40%** of intensities in each calibration run (which are dominated by background noise rather than bright peaks) and computes the robust **Median Absolute Deviation**:
     $$\sigma_{\text{MAD}} = 1.4826 \times \text{median}\!\left(|I - \tilde{I}|\right)$$
     (floored at $0.5\,\tilde{I}$ so quantized/zero-inflated detectors never report zero noise).
3. **Measure Scan Rate ($f_{\text{scan}}$) and Characteristic Peak Width ($\text{FWHM}_0$)**:
   - **Scan rate** $f_{\text{scan}}$ (in Hz = scans per second) is simply $1 / \text{median}(\Delta t)$ between consecutive scans.
   - **Characteristic peak width** $\text{FWHM}_0$ (in seconds): picks clean chromatographic traces across the gradient and directly measures how many seconds each peak stays above **50% of its own peak height** (half-maximum crossings)—never assuming a Gaussian shape!

---

### Stage 3: `m/z`-First MassGrid & Nonlinear Retention-Time Warping (`massgrid.py`)

#### What goes in
All raw `MS1Run` files + the calibrated physical tolerances from Stage 2.

#### Why we need this step
Right now, each sample is still an unsorted cloud of dots, and **LC columns slowly drift over time**—the exact same molecule might exit at `120.0 s` in Sample 1, `122.5 s` in Sample 10, and `118.2 s` in Sample 24 (and the drift isn't even a constant shift; early peaks might drift by `+1 s` while late peaks drift by `+6 s`). Before we can compare samples side-by-side, we must group dots by weight and line up their clocks.

#### Step-by-step inside Stage 3
1. **Step 3a — Extract Per-Run Mass Tracks (`extract_run_mass_tracks`)**:
   - For a single sample, sort *every* centroid dot by ascending `m/z` in $O(M \log M)$ time.
   - Walk down the sorted list and **cut** whenever the mass jump between two adjacent dots exceeds the calibrated tolerance $\text{tol}_{3.5\sigma}(m/z)$. Each unbroken cluster is a candidate **mass track** (one narrow `m/z` lane across the whole run).
   - *Splitting accidental chains*: Occasionally, tightly packed noise dots bridge two distinct masses into one overly wide chain. Any wide chain is split using fast $O(K \log K)$ **intensity-seeded `searchsorted` windowing** (start from the brightest dot, carve out its calibrated `m/z` window, repeat).
   - If the same scan accidentally produced two dots inside the same mass track, collapse them (sum their intensities, take their intensity-weighted average `m/z`).
   - Drop tiny transient glitches with fewer than $\text{clip}(\text{round}(0.65 \cdot \text{FWHM}_0 \cdot f_{\text{scan}}),\, 3,\, 6)$ scans.
2. **Step 3b — Build the Cross-Run Cohort MassGrid (`build_mass_grid`)**:
   - Runs Step 3a in parallel across CPU cores, then aligns matching mass tracks *across all $N$ samples* into **`MassGridRow`** objects.
   - Think of each `MassGridRow` as **one horizontal mass lane** (e.g. $m/z = 181.0708 \pm 0.0006\text{ Da}$) holding the raw time-series traces from every sample that saw an ion at that weight.
3. **Step 3c — Monotonic Nonlinear Retention-Time Warping (`fit_cohort_rt_warps`)**:
   - Pick **stable landmark peaks** (clean, bright peaks reliably present across the cohort) and compare each sample's raw peak time against the cohort's consensus median time.
   - Fit a **strictly monotonic piecewise-cubic Hermite spline** (`PchipInterpolator`) per sample mapping $\text{raw RT} \to \text{aligned consensus RT}$.
   - *Why "strictly monotonic" (`PCHIP`)?* A smooth polynomial spline can overshoot and make time go *backward*! `PCHIP` guarantees time only ever moves forward, uses safe constant-shift linear extrapolation at the very start/end of the run, and tracks the residual alignment error (MAD) for diagnostics.
4. **Step 3d — Materialize the 2D Cohort EIC Tensor (`materialize_cohort_tensor_fast`)**:
   - Project every `MassGridRow` onto one shared uniform aligned time grid (`dt` calibrated to the scan rate) using a fast Numba-compiled kernel (`materialize_run_track_jit`).
   - **What comes out**: For each mass lane, a clean **2D matrix (image) $X \in \mathbb{R}^{N \times T}$**:
     - **$N$ rows** = samples in the study,
     - **$T$ columns** = aligned time points across the gradient,
     - **Pixel value $X_{i,t}$** = signal intensity of Sample $i$ at aligned time $t$ (plus `m/z` error in `ppm` and dimensionless time $u = t / \text{FWHM}_0$).

---

### Stage 4: Non-Gaussian Consensus Integration & Shift-Invariant MCR-ALS (`consensus.py` + `_kernels.py`)

This is the **heart of ChromaFM Phase 1**—where 2D `(Samples × Time)` matrices are turned into exact, shape-agnostic metabolite peak areas.

#### Step 4a — Despiking & Finding Signal Islands (`extract_features_from_tensor`)
Given one mass lane's 2D matrix $X \in \mathbb{R}^{N \times T}$:
1. **Despiking**: Delete isolated 1-scan electronic spikes (a single bright dot surrounded by zeros on both sides).
2. **Cohort Max-Envelope**: Collapse all non-blank samples into a single 1D summary curve by taking the brightest sample at every time point:
   $$c_{\max}(t) = \max_{i \notin \text{blank}} X_{i,t}$$
   *Why `max` instead of `mean`?* Suppose a rare drug metabolite is present in only **2 out of 100 patients** (e.g., 2 patients taking ibuprofen). Taking the cohort average would dilute that peak by `50×` and lose it! Taking `max` preserves rare biomarkers at full strength.
3. **Rolling Baseline Subtraction**: On dense/noisy mass lanes (>25% non-zero scans), subtract a slow rolling **10th-percentile baseline** (window $\approx 10\,\text{FWHM}_0$) so constant chemical background doesn't look like a peak.
4. **Island Segmentation**:
   - Compute local noise $\sigma_{\text{local}} = \max(\sigma_{\text{MAD}},\, \text{MAD}_{\text{track}})$.
   - Mark contiguous time intervals ("islands") where $c_{\max}(t) > 2.5\,\sigma_{\text{local}}$ (bridging single-scan dropouts).
   - Keep only genuine chromatographic islands that satisfy:
     - Peak height $\ge 4.5\,\sigma_{\text{local}}$,
     - Width $\ge 0.55\,\text{FWHM}_0$,
     - Reject flat constant background bands and weak single-sample blips (when the cohort has $\ge 4$ runs).
   - Pad each island on the left and right by $0.60\,\text{FWHM}_0$ and subtract a conservative per-sample straight-line edge baseline connecting the left and right window edges.

Now each island is a small cropped 2D window $X_{\text{win}} \in \mathbb{R}^{N \times L}$ ($N$ samples × $L$ time points). There are **two cases**:

---

#### Step 4b — Case 1: Isolated Single Peak → Rank-1 Non-Parametric Consensus Integration (`integrate_isolated_peak_jit`)

*The problem*: Even after Stage 3's global RT warp, Sample 7's peak might still sit `0.4 seconds` left of Sample 12's peak (tiny local column jitter), and the peak might have a long asymmetric HILIC tail.

*The ChromaFM model*: Every sample $i$ in the window is modeled as a scaled, slightly shifted copy of **one shared non-parametric peak shape** $h(t)$ (normalized to unit area $\int h(t)\,dt = 1$):
$$X_i(t) \approx a_i \cdot h(t - \delta_i)$$
where:
- $h(t) \ge 0$ is the **consensus peak shape** shared by the whole cohort,
- $\delta_i$ is Sample $i$'s **bounded local micro-shift** (just enough to absorb tiny residual jitter without jumping onto a neighbor peak),
- $a_i \ge 0$ is Sample $i$'s **exact integrated peak area**.

ChromaFM solves this in a fast Numba-compiled loop alternating two simple steps:
1. **Micro-shift & area step**: For each sample $i$, slide the current consensus shape $h(t)$ across the allowed tiny shifts $\delta_i$ using fast cross-correlation, pick the best shift, and compute the exact optimal non-negative area $a_i$.
2. **Non-Gaussian shape update (PAVA)**: Shift all active samples back into alignment, average them (weighted by intensity so bright clean samples dominate), and run the **exact $O(L)$ Pool Adjacent Violators Algorithm (`project_unimodal_jit`)**.

> **How PAVA works in plain English**:  
> PAVA takes any bumpy curve and finds the mathematically closest curve that satisfies ONLY two physical laws:
> 1. **Non-negative** ($h(t) \ge 0$), and
> 2. **Unimodal** (rises monotonically up to one apex, then falls monotonically after the apex).
>
> That's it! It **never** forces the peak to be a symmetric Gaussian bell curve. If the real molecule has a steep front wall and a long 10-second HILIC tail—or a flat overloaded top—PAVA reproduces that exact shape with zero distortion!

Finally, integration boundaries $[t_{\text{start}}, t_{\text{end}}]$ are drawn where the shared consensus shape $h(t)$ drops to **1.5% of its apex height**. Every sample in the study (including faint samples and QCs!) gets integrated across the **exact same relative peak window**—completely eliminating classic gap-filling artifacts.

---

#### Step 4c — Case 2: Co-Eluting Isomers & Hidden Shoulders → Shift-Invariant Unimodal MCR-ALS (`mcr_als_k2_jit`)

*The problem*: Two different structural isomers (say, leucine and isoleucine) have the **exact same molecular weight** (`m/z`) and exit the column only 2 seconds apart, merging into a double-humped camel peak—or one big peak with a sneaky "shoulder" on its side!

*How ChromaFM detects when to split an island*:
1. **Visible double peak**: Smooth the representative profile with a Savitzky-Golay filter; if there are $\ge 2$ distinct peaks separated by a genuine valley (valley depth $\le 0.88$ of the shorter peak), trigger deconvolution.
2. **Hidden shoulder detector (`_detect_hidden_shoulder_svd`)**: Even if there is *no visible valley* (the two isomers overlap too tightly), **different patients have different ratios of Isomer A vs. Isomer B**! Checking the **Singular Value Decomposition (SVD)** of the $N \times L$ window matrix immediately exposes whether the matrix has **rank 2** (two independent chemical patterns varying across patients) on any clean wide island ($\text{SNR} \ge 12$, width $\ge 2.2\,\text{FWHM}_0$).

*How ChromaFM unmixes the overlapping peaks*:
It factorizes the window $X_{\text{win}} \in \mathbb{R}^{N \times L}$ into $K$ separate unimodal consensus shapes $h_1(t), \dots, h_K(t)$ and per-sample areas $W_{ik} \ge 0$ with bounded micro-shifts $\delta_{ik}$:
$$X_i(t) \approx \sum_{k=1}^{K} W_{ik}\, h_k(t - \delta_{ik})$$
- For **$K = 2$** (which covers >95% of co-eluting isomer pairs), ChromaFM uses a **closed-form vectorized 2-component Non-Negative Least Squares (NNLS) solver compiled in Numba** (`mcr_als_k2_jit`) instead of slow iterative SciPy calls—making unmixing ~10× faster.
- Every iteration, each component shape $h_k$ is projected back onto the unimodal non-negative cone with **PAVA** and normalized to unit area.
- Out come $K$ cleanly separated metabolite features, each flagged with `is_deconvolved = True`.

---

#### Step 4d — Analytical Quality Metrics & Phase 2 EIC Patches
For every extracted feature, Stage 4 computes:
1. **USP Asymmetry Factor ($A_s = b / a$)** at 10% of peak height (tracks HILIC tailing/fronting quantitatively).
2. **Data Quality Score ($\text{DQS} \in [0, 1]$)**—a weighted average of 5 orthogonal physical quality checks:
   $$\text{DQS} = 0.35\,s_{\text{coherence}} + 0.30\,s_{\text{SNR}} + 0.15\,s_{m/z} + 0.12\,s_{\text{scans}} + 0.08\,s_{\text{rep}}$$
   - $s_{\text{coherence}}$ (**35%**): How closely each sample's raw peak matches the clean unimodal consensus shape (median cosine similarity calibrated over $[0.5, 1.0]$).
   - $s_{\text{SNR}}$ (**30%**): Sigmoid-scaled log Signal-to-Noise Ratio.
   - $s_{m/z}$ (**15%**): How tightly the ion's measured weight stayed inside $3.5\sigma_{m/z}$ across the peak.
   - $s_{\text{scans}}$ (**12%**): Whether the peak has enough time points (scans) to define a true curve.
   - $s_{\text{rep}}$ (**8%**): Whether the feature appears consistently across multiple samples rather than a single run.
3. **32-Point EIC Shape Patches (`eic_patches.npz`)**: Resamples each sample's micro-shifted peak window onto a fixed 32-point mini-curve—feeding the exact non-Gaussian peak shape directly into ChromaFM's Phase 2 Foundation Model!

---

### Stage 5: Isotope/Adduct Grouping & Paired DDA MS2 Linking (`grouping.py`)

#### Why we need this step
In electrospray ionization (**ESI**), **one single real metabolite** frequently creates **3 to 10 separate feature rows** at the exact same retention time:
- Its main ion (`[M+H]+`),
- Its heavy carbon isotope (`+1.003355 Da` from natural $^{13}\text{C}$, or `+2.006710 Da` for two $^{13}\text{C}$ atoms, or `+0.501677 Da` if doubly charged $z=2$),
- Salt/solvent adducts like sodium (`[M+Na]+`), ammonium (`[M+NH4]+`), potassium (`[M+K]+`), water loss (`[M+H-H2O]+`), or acetonitrile (`[M+ACN+H]+`) in positive mode (and `[M-H]-`, `[M+Cl]-`, formate `[M+HCOO]-`, acetate `[M+CH3COO]-`, etc. in negative mode).

#### Step-by-step inside Stage 5
1. **`khipu`-Style Fast $O(N \log N)$ Degeneracy Grouping (`group_degenerate_features`)**:
   - Sort all extracted features by `m/z` and use vectorized binary search (`np.searchsorted`) to test exact isotope and polarity-specific adduct mass differences.
   - Two ions are linked as siblings of the **same parent compound** only if ALL three physical proofs agree:
     1. **Same arrival time**: $|\Delta \text{RT}| \le \max(0.55\,\text{FWHM}_0,\, 1.5\text{ s})$,
     2. **Same peak shape**: consensus elution curve Pearson correlation $\ge 0.75$,
     3. **Same pattern across patients**: cross-sample abundance correlation $\ge 0.70$ (when $N \ge 4$ samples).
   - Connected siblings are merged via a Union-Find (disjoint-set) structure into one **`PseudospectrumGroup`** (`group_id`) with an inferred neutral mass, adduct annotation, and empirical $M+1/M$ isotope ratio (which tells Phase 2 roughly how many carbon atoms the molecule has!).
2. **Paired DDA MS2 Linking (`link_paired_ms2`)**:
   - Takes any DDA MS2 fragmentation scans read in Stage 1 and matches them to their parent MS1 feature by calibrated precursor `m/z` tolerance and warped peak window $[t_{\text{start}}, t_{\text{end}}]$.
   - Picks the brightest / closest-to-apex MS2 spectrum per feature and saves it to `paired_ms2.parquet` (used **strictly** during Phase 2 pretraining & cross-study evaluation—never needed at inference!).

---

### Stage 6: Standard Outputs & Interactive Visual Audit (`diagnostics.py`)

Every study extraction writes one clean, self-contained output directory:

| Output File | What’s Inside & Who Uses It |
| :--- | :--- |
| **`features.parquet`** | The main feature table: `m/z`, aligned RT, `DQS`, asymmetry, `SNR`, `m/z` stability, `group_id`, `adduct`, `is_deconvolved`, plus per-sample peak areas and heights. |
| **`features_mzmine.csv`** | Standard MZmine 4-compatible CSV table so analytical chemists can drop ChromaFM directly into existing downstream workflows. |
| **`eic_patches.npz`** | Compressed `(Features × Samples × 32)` EIC shape arrays fed into ChromaFM Phase 2. |
| **`paired_ms2.parquet`** | Linked DDA MS2 fragmentation spectra (for Phase 2 `DreaMS` chemical distillation & evaluation). |
| **`runs_metadata.parquet` & `summary.json`** | Auto-calibrated metrology constants ($\sigma_{m/z}$, $\alpha$, $\text{FWHM}_0$, $\text{MAD}$), sample roles, Pooled-QC & dilution summary stats, and stage-by-stage timings. |
| **`audit.html`** | A standalone interactive HTML report you can open in any web browser—showing overlaid cohort EIC curves, exact consensus peak boundaries, and MCR-ALS deconvolved isomer curves so a chemist can **visually verify** peak integration in seconds! |
