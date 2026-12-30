# ChromaFM Phase 1 — Hybrid Physics + Neural LC-MS1 Feature Extractor (Forward Pass & Training)

This document provides a complete technical specification of ChromaFM's production Phase 1 LC-MS1 feature extractor (**MassGrid + `ChromaFM-Peak` + `Cohort-MassGAT`**), covering:
1. **Part I — Forward Pass (End-to-End Inference Pipeline)**: from raw `.mzML` / `.mzXML` / ZSTD Parquet spectra to consensus non-Gaussian feature tables, directed neutral-mass pseudo-spectra, 32-pt EIC patches, and paired DDA MS2 spectra.
2. **Part II — Training Pipeline**: the zero-leakage 3-stage curriculum (Self-Supervised Half-Cohort Noise2Noise pretraining $\to$ Mixed Real + Synthetic Fine-Tuning $\to$ Semi-Supervised Cohort-MassGAT training).

---

## 1. Design Principles & System Overview

ChromaFM Phase 1 is a **hybrid physics + neural** cohort consensus extractor built around four strict constraints:

1. **100% Parameter-Free & Instrument-Agnostic**: No manual ppm tolerance, noise threshold, or peak-width settings. Every physical scale ($\sigma_{m/z}(m)$, $\text{MAD}_{\text{noise}}$, $\text{FWHM}_0$, $f_{\text{scan}}$) is self-measured directly from each study's raw data, and all EIC windows are normalized into dimensionless physical coordinates before entering any neural network.
2. **No Gaussian Peak Shape Assumption**: Peaks frequently exhibit severe HILIC tailing, fronting, detector-saturated flat-tops, or co-eluting isobaric shoulders. `ChromaFMPeakNet` predicts dense frame-level support masks and multi-apex heatmaps rather than fitting parametric Gaussians.
3. **True Order-Invariant Cohort Consensus Integration**: Runs are never peak-picked independently and gap-filled ad hoc. The cohort is aligned globally into 2D `N × T` EIC tensors (`MassGrid`), segmented jointly, and integrated directly on raw intensities via exact trapezoidal integration (**zero neural intensity hallucination**).
4. **Cohort-Level Chemical Graph Inference**: `CohortMassGATNet` validates candidate peaks collectively using isotope, adduct, in-source loss, and homodimer relationships enriched with **cohort cross-sample abundance correlation**.

```mermaid
flowchart TB
    subgraph INF["Part I: Forward Pass (Inference on Any Unseen Cohort)"]
        direction LR
        R["Raw LC-HRMS Runs<br/>(.mzML / .mzXML / Parquet)"] --> M["1. I/O & Self-Calibrating<br/>Study Metrology<br/>(σ_mz, MAD, FWHM_0)"]
        M --> G["2. Order-Invariant MassGrid<br/>& PCHIP RT Warping<br/>(N × T Cohort Tensors)"]
        G --> W["3. Dimensionless 7-Ch<br/>Sliding EIC Windows<br/>(L = 128 = 16·FWHM_0)"]
        W --> P["4. ChromaFMPeakNet<br/>(0.81M params)<br/>Mask + Apex + Qual + Emb"]
        P --> D["5. Non-Gaussian Decode &<br/>Exact Trapezoid Integration<br/>(Zero Hallucination)"]
        D --> C["6. Cohort-MassGAT<br/>(~95k params)<br/>Collective Pruning & Grouping"]
        C --> O["Outputs: features.parquet,<br/>eic_patches.npz (fp16),<br/>paired_ms2.parquet, audit.html"]
    end

    subgraph TRN["Part II: Zero-Leakage 3-Stage Training (375 SSL Studies Only)"]
        direction LR
        T1["Stage 1: ChromaFM-Peak SSL<br/>573k unlabeled windows<br/>Half-Cohort Noise2Noise +<br/>40% Span Masking"] --> T2["Stage 2: Mixed Fine-Tuning<br/>12k Synthetic Non-Gaussian +<br/>52k Real DDA/QC Pseudo-Labels<br/>(Discriminative LR 0.25x)"]
        T2 --> T3["Stage 3: Cohort-MassGAT<br/>Semi-Supervised Real Graphs +<br/>8k Synthetic 4-Regime Graphs<br/>(Masked BCE + Consistency)"]
    end

    T2 -. "peak_ft_best.pt" .-> P
    T3 -. "cohort_gat_best.pt" .-> C
```

---

## Part I — Forward Pass (End-to-End Inference Pipeline)

Orchestrated by `extract_study()` / `_extract_with_peak_and_gat()` in [`src/chromafm/extractor/pipeline.py`](../src/chromafm/extractor/pipeline.py).

### Stage 1: Streaming I/O, Auto-Centroiding & Self-Calibrating Metrology
**Files**: [`src/chromafm/extractor/io.py`](../src/chromafm/extractor/io.py), [`src/chromafm/extractor/metrology.py`](../src/chromafm/extractor/metrology.py)

1. **CSR Run Representation (`MS1Run`)**:
   - Reads `.mzML(.gz)`, `.mzXML(.gz)`, or ZSTD Parquet runs into contiguous CSR arrays (`mz: float64`, `intensity: float32`, `scan_offsets: int64`, `scan_rts_sec: float64`) plus optional DDA `MS2Spectrum` objects.
   - Automatically detects profile-mode spectra and applies a vectorized 3-point intensity-weighted centroider above a per-scan lower-30% baseline ripple floor.
2. **Self-Calibrating `StudyMetrology`** (measured on up to 10 strided non-blank runs, prioritizing Pooled QCs):
   - **Mass accuracy $\sigma_{m/z}(m)$ & analyzer scaling exponent $\alpha$**: Matches top-120 centroids across up to 250 consecutive scan pairs per run (requiring intensity coherence $0.25 \le I_{s+1}/I_s \le 4.0$), divides median/p95 consecutive-scan ppm differences by $0.6745\sqrt{2}$ / $\sqrt{2}$, and regresses $\log(\text{ppm})$ vs $\log(m/400)$ to infer $\alpha$ ($\approx 0.5$ Orbitrap, $\approx 0.0$ Q-TOF/timsTOF, $\approx 1.0$ FT-ICR):
     $$\sigma_{m/z}(m) = \sigma_{400} \cdot m \cdot 10^{-6} \cdot \left(\frac{m}{400}\right)^{\alpha}$$
   - **Baseline noise floor (`noise_floor_mad`)**: $1.4826 \times \text{MAD}$ of the lower 40% intensity tail.
   - **Characteristic peak width (`median_fwhm_sec`, $\text{FWHM}_0$)** & **scan rate (`scan_rate_hz`)**: Measured non-parametrically from half-maximum crossings across clean chromatographic traces.

### Stage 2: Order-Invariant $m/z$-First MassGrid & Nonlinear RT Warping
**File**: [`src/chromafm/extractor/massgrid.py`](../src/chromafm/extractor/massgrid.py)

1. **Per-Run Mass Tracks (`extract_run_mass_tracks`)**:
   - Sorts all centroids by ascending $m/z$ in $O(M \log M)$, splits single-linkage clusters wherever $\Delta m/z > \text{tol}_{3.5\sigma}(m/z)$, recursively splits overly wide chains via intensity-seeded `searchsorted` windowing, merges duplicate same-scan centroids, and enforces a contiguous chromatographic run filter ($\ge \text{clip}(\text{round}(0.65 \cdot \text{FWHM}_0 \cdot f_{\text{scan}}), 3, 6)$ scans with gap $\le 2$ and peak $\ge 4 \cdot \text{MAD}_{\text{noise}}$).
   - For large Parquet cohorts ($>24$ runs), runs in parallel across persistent non-CUDA `spawn` worker processes (`_stream_track_worker`), discarding raw MS1 centroids immediately after track extraction.
2. **Global Cohort `MassGrid` (`build_mass_grid`)**:
   - Aligns all per-run tracks simultaneously across the cohort (order-invariant: immune to file-order alignment leakage) into up to `15,000` `MassGridRow` objects.
3. **Monotonic Nonlinear RT Warping (`fit_cohort_rt_warps`)**:
   - Fits a strictly monotonic piecewise-cubic Hermite spline (`PchipInterpolator`) per run from stable cohort landmarks, mapping raw scan RTs onto a shared `aligned_rt` grid.
4. **Bounded-RAM Chunked Tensor Materialization (`materialize_cohort_tensor_fast`)**:
   - Materializes tracks in dynamic chunks scaled inversely to run count:
     $$\text{chunk\_sz} = \text{clip}\!\left(\left\lfloor \frac{32{,}000}{N_{\text{runs}}} \right\rfloor,\ 8,\ 512\right)$$
     keeping peak tensor RAM at ~1–2 GB even on 500–1,000+ run megastudies.
   - Each `CohortEICTensor` holds aligned intensities $X \in \mathbb{R}^{N \times T}$ and mass residuals $\Delta m/z_{\text{ppm}} \in \mathbb{R}^{N \times T}$ (`NaN` where $X = 0$).

### Stage 3: Dimensionless 7-Channel Sliding EIC Windows
**File**: [`src/chromafm/peak_ssl/features.py`](../src/chromafm/peak_ssl/features.py) (`build_track_sliding_pack`)

Every `CohortEICTensor` is resampled onto a uniform **dimensionless time grid** with bin spacing $\Delta t = \text{FWHM}_0 / 8$ (`POINTS_PER_FWHM = 8.0`). Each neural input window has length $L = 128$ bins, spanning exactly **$16 \times \text{FWHM}_0$** regardless of whether peaks are 1.5 s UHPLC peaks or 20 s HILIC peaks.

- **100% Active RT Coverage**: 50%-overlapping sliding windows (`stride = 64` bins) are placed across all stretches where $\max_i X_{i,t} \ge 3.0 \cdot \text{MAD}_{\text{noise}}$ (no hard window cap per track).
- **Compute-Once GIL-Free Numba Kernel**: `_resample_2d_linear_numba` + `_compute_track_stats_sparse_numba` (`@njit(nogil=True, cache=True)`) compute all 7 base channel arrays **once** per track over only the active bin union using nonzero-only sorting and lazy $\Delta m/z$ interpolation, then slice every window in $O(1)$.

| Channel | Name | Mathematical Definition | Physical Role |
| :---: | :--- | :--- | :--- |
| **0** | Cohort Median Shape | $\text{median}_i(X_{i,t}) / \max_t \text{median}_i(X)$ | Core conserved peak morphology across cohort |
| **1** | Cohort P90 Shape | $\text{P90}_i(X_{i,t}) / \max_t \text{P90}_i(X)$ | Retains sparse case-only biomarkers (present in $\ge 10\%$ of runs) |
| **2** | Cohort Max Shape | $\max_i(X_{i,t}) / \max_{i,t} X$ | Reveals rare signals vs single-run electronic spikes |
| **3** | Detection Fraction | $\frac{1}{N} \sum_{i=1}^N \mathbb{I}(X_{i,t} > 2\,\text{MAD}_{\text{noise}})$ | Cohort reproducibility profile across RT |
| **4** | Cohort Log-SNR | $\text{clip}\!\left(\frac{1}{10}\log(1 + \text{P90}_i(X_{i,t}) / \text{MAD}_{\text{noise}}),\ 0,\ 2.5\right)$ | Detector-gain-invariant signal strength |
| **5** | Signed Mass Residual | $\text{clip}\!\left(\text{median}_{X>0}(\Delta\text{ppm}) / (3\,\sigma_{m/z}),\ -2,\ 2\right)$ | Detects co-eluting isobaric shoulders via $\Delta\text{ppm}$ step jumps |
| **6** | Mass Residual Dispersion | $\text{clip}\!\left(\text{MAD}_{X>0}(\Delta\text{ppm}) / (3\,\sigma_{m/z}),\ 0,\ 2\right)$ | Separates tight chemical ions from jagged mass-drifting noise |

Alongside the `(7, 128)` tensor, each window receives a **5-D self-measured continuous metrology vector**:
$$m = \left[\log(1 + \sigma_{m/z}),\ \log(1 + \text{FWHM}_0),\ \log(1 + f_{\text{scan}}),\ \frac{\log(1 + N_{\text{runs}})}{6},\ \text{clip}(\alpha, -0.5, 1.5)\right]$$

### Stage 4: `ChromaFMPeakNet` Forward Pass (~0.81M Parameters)
**File**: [`src/chromafm/peak_ssl/model.py`](../src/chromafm/peak_ssl/model.py) (`ChromaFMPeakNet`, `ChromaFMPeakConfig`)

Batched GPU inference (`batch_size = 512`, `bfloat16` autocast on CUDA):

```mermaid
flowchart LR
    X["Input EIC<br/>(B, 7, 128)"] --> S["Multi-Scale Conv1D Stem<br/>k=3 (42ch) || k=7 (42ch) || k=15 (44ch)<br/>→ LN → GELU → Linear(128)"]
    M["Metrology Vector<br/>(B, 5)"] --> F["Metrology FiLM<br/>Linear(5→128) → GELU → Linear(256)<br/>h·(1 + 0.25·tanh(γ)) + β"]
    S --> ADD["FiLM + PosEmb(128,128)<br/>(+ Optional Modality Emb)"]
    F --> ADD
    ADD --> T["4× Pre-Norm 1D Transformer<br/>d=128, heads=4, FFN=384<br/>→ Final LayerNorm"]
    T --> MH["Mask Head (128→64→1)<br/>peak_mask_logits (B, 128)"]
    T --> AH["Apex Head (128→64→1)<br/>apex_logits (B, 128)"]
    T --> AP["Attention Pooling<br/>softmax(Linear(128→1))"]
    AP --> QH["Quality Head (128→64→1)<br/>quality_logit (B,)"]
    AP --> EH["L2-Norm Linear(128→32)<br/>peak_embed (B, 32)"]
```

- **Multi-Scale Conv Stem (`_MultiScaleConvStem`)**: Parallel 1D convolutions with receptive fields $k = 3$ ($0.375\,\text{FWHM}_0$, sharp apexes), $k = 7$ ($0.875\,\text{FWHM}_0$, peak core), and $k = 15$ ($1.875\,\text{FWHM}_0$, long HILIC tails/fronts).
- **Continuous Metrology FiLM**: Always active; modulates every frame representation by the study's self-measured metrology.
- **Optional Categorical Metadata FiLM**: Embeddings for analyzer, chromatography, and polarity (`0 = unknown` at inference; trained with 50% modality dropout so inference requires **zero** external metadata).
- **4× Pre-Norm 1D Transformer Blocks**: Full self-attention across all 128 frames ($16\,\text{FWHM}_0$), enabling global context comparison between baseline, peak tails, and neighboring co-eluting shoulders.
- **Outputs**:
  - `peak_mask_logits` $(B, 128) \xrightarrow{\sigma} p_{\text{mask}}(t)$: non-Gaussian peak support probability.
  - `apex_logits` $(B, 128) \xrightarrow{\sigma} p_{\text{apex}}(t)$: multi-peak apex probability heatmap.
  - `quality_logit` $(B,) \xrightarrow{\sigma} q \in [0, 1]$: learned window peak quality score.
  - `peak_embed` $(B, 32)$: L2-normalized morphological embedding fed downstream into `CohortMassGATNet`.

### Stage 5: Non-Gaussian Peak Decoding & Exact Physics Area Integration
**File**: [`src/chromafm/peak_ssl/model.py`](../src/chromafm/peak_ssl/model.py) (`decode_and_integrate_peaks`, `extract_peaks_from_cohort_tensors`)

Neural probabilities define **only peak boundaries and candidate validity** — peak abundances are **always** integrated directly from raw intensities (executed in parallel across threads using GIL-free Numba kernels `_compute_window_bg_numba` & `_integrate_peak_slice_numba`):

1. **Permissive Candidate Gate (when GAT is active)**:
   - With `Cohort-MassGAT`: `quality_thresh = 0.22`, `mask_thresh = 0.45`, `apex_thresh = 0.32`, `min_snr = 2.0` (intentionally permissive so weak real $^{13}\text{C}$ isotopes and minor adducts enter the chemical graph for collective rescue).
   - Standalone `ChromaFM-Peak` (no GAT): `quality_thresh = 0.50`, `mask_thresh = 0.45`, `apex_thresh = 0.35`, `min_snr = 3.0`.
2. **Contiguous Active Regions & Multi-Apex Co-Elution Splitting**:
   - Finds contiguous bins where $p_{\text{mask}}(t) \ge 0.45$ (width $\ge 3$ bins).
   - Detects local maxima in $p_{\text{apex}}(t) \ge \tau_{\text{apex}}$ via greedy NMS (`min_apex_sep = 5` bins $= 0.625\,\text{FWHM}_0$; fallback at $0.20$ for flat-top overloaded peaks).
   - Splits multi-apex regions cleanly at the composite valley:
     $$t_{\text{cut}} = \arg\min_{t \in (a_k,\, a_{k+1})} \left[\text{P90}(t) \cdot \max(p_{\text{mask}}(t), 0.05)\right]$$
3. **2%-Foot Tail Descent**:
   - Outer (non-valley) edges gently descend up to 6 bins until the precomputed cohort P90 EIC reaches $2\%$ of the peak maximum or turns upward — ensuring tight sigmoid masks never clip asymmetric tails under run-to-run RT jitter.
4. **Capped Local Baseline Subtraction & Exact Trapezoidal Integration**:
   - Per-run window background $b_i$ is estimated as the 25th percentile of inactive bins (or 10th percentile if $<4$ inactive bins), capped at $\le 10\%$ of each run's local peak apex so solvent bleed is removed without chopping true signals:
     $$\tilde{X}_{i,t} = \max\!\left(X_{i,t} - \min(b_i,\ 0.10 \cdot \max_{s \in [s_i, e_i]} X_{i,s}),\ 0\right)$$
   - Enforces per-peak physics SNR ($\text{P90}(\max_t \tilde{X}_{i,t}) \ge \text{min\_snr} \cdot \text{MAD}_{\text{noise}}$) and cohort presence ($\ge \max(2, \lceil 0.10 N \rceil)$ runs for $N \ge 4$).
   - Integrates exact per-run areas in `float64` via the trapezoidal rule:
     $$A_i = \sum_{t = s_i + 1}^{e_i} \frac{1}{2}\left(\tilde{X}_{i,t-1} + \tilde{X}_{i,t}\right)(r_t - r_{t-1})$$
5. **Per-Track Window Deduplication & Compact Patch Capture**:
   - Ranks candidate peaks across overlapping sliding windows by $q \cdot p_{\text{apex}} \cdot w_{\text{center}}$ (preferring interior-centered peaks over clipped window edges) and deduplicates peaks within $0.6\,\text{FWHM}_0$ or $\ge 45\%$ RT interval overlap.
   - Resamples each candidate peak's `[start_rt, end_rt]` interval to a 32-point `[0, 1]`-normalized `float16` EIC patch (`eic_patches`) for downstream Phase 2 foundation model tokenization.

### Stage 6: `CohortMassGATNet` Collective Validation & Directed Neutral-Mass Grouping
**Files**: [`src/chromafm/extractor/grouping.py`](../src/chromafm/extractor/grouping.py), [`src/chromafm/peak_ssl/gat.py`](../src/chromafm/peak_ssl/gat.py)

Inspired by MassGAT (Pinart et al., 2026) and upgraded from single-file to **cohort level** (~95k parameters, pure PyTorch with zero PyG dependency):

1. **$O(N \log N)$ Cohort Chemical Graph (`build_cohort_chemical_graph`)**:
   - **Nodes ($N \times 42$)**: 32-D `peak_embed` from `ChromaFMPeakNet` concatenated with 10 scalar cohort-physics features:
     `[log10_mz_norm, mz_stability, log_snr, quality_score, apex_conf, presence_frac, log_width_fwhm, z_log_area, rel_rt, log_degree]`.
   - **Edges ($E \times 12$)**: Candidate chemical links found by $m/z$-sorted `searchsorted` queries within $\Delta\text{RT} \le \max(0.65\,\text{FWHM}_0, 1.5\text{ s})$ and calibrated $4.5\sigma_{m/z}$ tolerance across four relationship classes:
     - **Isotopes**: $^{13}\text{C}$ ($+1.003355\text{ Da}$, $z=1,2$), $2\times{}^{13}\text{C}$, $^{34}\text{S}$ / $^{37}\text{Cl}$ ($+1.99705\text{ Da}$).
     - **Adducts** (polarity-specific): e.g., $+\text{Na}-\text{H}$, $+\text{K}-\text{H}$, $+\text{NH}_4-\text{H}$, $+\text{ACN}$, $+\text{HCOOH}$, $+\text{CH}_3\text{OH}$ (pos); $+\text{Cl}-\text{H}$, $+\text{HCOOH}$, $+\text{CH}_3\text{COOH}$, $+\text{Na}-\text{H}$, $+\text{TFA}$ (neg).
     - **In-Source Neutral Losses**: $-\text{H}_2\text{O}$, $-\text{NH}_3$, $-\text{CO}$, $-\text{CO}_2$, $-\text{HCOOH}$, $-\text{Hexose}$.
     - **Homodimers**: $[2\text{M}+\text{H}]^+$, $[2\text{M}+\text{Na}]^+$, $[2\text{M}-\text{H}]^-$, $[2\text{M}+\text{Na}-2\text{H}]^-$.
   - Every candidate edge passes elution profile correlation ($\ge 0.35$) and **cohort cross-sample abundance correlation** ($\ge 0.20$ for $N \ge 4$), encoding a 12-D physics vector: `[4-D rel one-hot, shape_corr, abund_corr, norm_rt_err, norm_mz_err, log10_area_ratio, c13_plausibility, co_detection_jaccard, monotone_flag]`.
2. **Residual Gated GAT Forward Pass (`CohortMassGATNet`)**:
   - Encodes nodes ($42 \to 64$) and edges ($12 \to 32$), expands undirected edges to bidirectional directed edges, and applies **4 Residual Gated GAT layers** (`n_blocks=2 × layers_per_block=2`, `n_heads=4`, `d_hidden=64`):
     $$g_e = \sigma\!\left(\text{MLP}\big[h_u \,\|\, h_v \,\|\, e_{uv}\big]\right), \qquad \alpha_{uv}^{(k)} = \text{softmax}_{u \in \mathcal{N}(v)}\!\left(\text{LeakyReLU}\!\left(\frac{q_v^{(k)} \cdot k_u^{(k)}}{\sqrt{d_h}} + W_e^{(k)} e_{uv}\right)\right)$$
     $$h_v \leftarrow \text{LN}\!\left(h_v + W_o \sum_{u \in \mathcal{N}(v)} g_{uv}\,\alpha_{uv}\,(v_u + U_e e_{uv})\right)$$
     The learned edge gate $g_e \in [0, 1]$ prevents noisy accidental edges from corrupting clean chemical components.
   - Applies a residual node FFN and **concatenates initial and message-passed node representations** (`shared_proj([h0 || h])`) so degree-0 singletons retain their full `ChromaFMPeakNet` signal.
   - Emits parallel `node_logits` ($N$), `edge_logits` ($E$), and mean+max pooled `comp_logits` ($C$).
   - **Exact Connected-Component Chunking (`_run_gat_inference_chunked`)**: Because message passing never crosses connected components, graphs exceeding `50k` nodes or `150k` edges are evaluated in exact component batches ($\le 250\text{ MB}$ peak VRAM, with automatic CPU fallback on oversized components or OOM).
3. **Standalone High-Confidence Singleton Safeguard**:
   - Peaks with `node_prob >= gat_node_thresh` (default `0.35`) are retained, **plus** any isolated singleton meeting `quality_score >= 0.85 and presence_frac >= 0.50 and snr >= 6.0` is preserved (boosting its calibrated score to $\min(0.95, \max(\tau + 0.05, 0.85 \cdot q))$). This guarantees GAT rescues weak real isotopes/adducts and prunes noisy artifacts without ever discarding rock-solid metabolites whose $^{13}\text{C}$ partner fell below the MS1 noise floor.
4. **Directed Neutral-Mass Pseudo-Spectra & Exports**:
   - `annotate_pseudospectrum_graph()` scores root ions over validated edges (`edge_prob >= 0.50`), performs weighted neutral-mass regression, and emits `PseudospectrumGroup` records.
   - `link_paired_ms2()` links representative DDA MS2 spectra to validated features within calibrated $m/z$ and RT bounds.
   - `export_feature_outputs()` writes `features.parquet`, `eic_patches.npz` (streaming `float16`), `paired_ms2.parquet`, `runs_metadata.parquet`, `summary.json`, and optional interactive `audit.html`.

---

## Part II — Training Pipeline (Zero-Leakage 3-Stage Curriculum)

### Zero-Leakage Study Isolation
All training data across **all three stages** (unlabeled SSL windows, real pseudo-labels, and real chemical graphs) is drawn **strictly from a fixed pool of 375 SSL-pretraining studies** (out of the ~2,600-unit global corpus). Every validation split inside training is strictly **study-level** (no shared studies between train and val), and all Phase 1 paper benchmarks ([`docs/04_phase1_benchmarks.md`](04_phase1_benchmarks.md)) explicitly exclude all 375 study IDs for 100% zero-shot evaluation.

---

### Stage 1: Self-Supervised Pretraining of `ChromaFMPeakNet` (Half-Cohort Noise2Noise + Span Masking)
**Scripts**: [`scripts/extract_eic_ssl_dataset.py`](../scripts/extract_eic_ssl_dataset.py), [`scripts/train_peak_ssl.py`](../scripts/train_peak_ssl.py) (`--mode ssl`)

1. **Unlabeled Real Corpus (`peak_ssl_data_v2`)**:
   - Extracts **573,603 real unlabeled EIC windows** (`521,676` train across `337` studies / `51,927` val across `38` studies) spanning Orbitrap, Q-TOF, timsTOF, RP-C18, HILIC, positive & negative modes (up to 16 runs and 1,200 active + baseline windows per unit, jittered by $\pm 2.5\,\text{FWHM}_0$ so peaks appear at arbitrary positions).
   - For every window, the cohort's runs are randomly split into two **disjoint halves** $(\text{Half A}, \text{Half B})$ of $N/2$ runs each, producing two independent 7-channel views `(half_a, half_b)` of the exact same chemical ions under independent instrument noise and RT jitter.
2. **Leak-Free Contiguous Span Masking (`sample_contiguous_span_mask`)**:
   - Masks ~40% of frames (`mask_ratio = 0.40`) using contiguous spans of `4–12` bins ($0.5\text{–}1.5\,\text{FWHM}_0$, covering full apexes, tails, or $\Delta\text{ppm}$ transitions).
   - Masked frames are **zeroed before the multi-scale conv stem** (preventing $k = 7, 15$ convolutions from leaking masked inputs) and then replaced by a learned `mask_token`.
3. **Symmetric Half-Cohort Noise2Noise Loss (`peak_ssl_loss`)**:
   - Runs a fused $2B$ forward pass predicting `recon_a` from masked `half_a` and `recon_b` from masked `half_b`.
   - **Cross-half reconstruction ($\mathcal{L}_{\text{N2N}}$)**: Reconstructs clean `half_b` from masked `half_a` (and vice versa) using Smooth-L1 ($\beta = 0.15$) weighted by active-peak importance $w(t) = 1 + 4 \cdot \max(\text{ch}_1(t), \text{ch}_3(t))$ so the model cannot cheat by predicting zeros, with **75% weight on masked spans** (inpainting peak shapes & $\Delta\text{ppm}$) and **25% on unmasked frames** (denoising):
     $$\mathcal{L}_{\text{N2N}} = \frac{1}{2}\Big[\mathcal{L}_{\text{recon}}(\hat{X}_A, X_B; M_A) + \mathcal{L}_{\text{recon}}(\hat{X}_B, X_A; M_B)\Big]$$
   - **Cross-half embedding invariance ($\mathcal{L}_{\text{inv}}$)**: Stop-gradient cosine alignment between `peak_embed` of Half A and Half B.
   - **VICReg variance floor ($\mathcal{L}_{\text{var}}$)**: Prevents dimensional collapse by penalizing embedding dimensions whose std falls below $0.8 / \sqrt{32}$.
   - **Total SSL objective**:
     $$\mathcal{L}_{\text{SSL}} = \mathcal{L}_{\text{N2N}} + 0.20\,\mathcal{L}_{\text{inv}} + 0.50\,\mathcal{L}_{\text{var}}$$
4. **Optimization**:
   - All float16 shards are cached directly in GPU VRAM (~2.1 GB for 573k windows), trained for `12` epochs with `AdamW` (`lr = 1e-3`, `weight_decay = 1e-2`), cosine annealing, `bf16` autocast, 50% random horizontal time-flip, and 50% modality dropout (`val_n2n` converged cleanly to `0.0857`).

---

### Stage 2: Mixed Real + Synthetic Fine-Tuning of `ChromaFMPeakNet`
**Scripts**: [`scripts/extract_peak_real_pseudolabels.py`](../scripts/extract_peak_real_pseudolabels.py), [`scripts/train_peak_ssl.py`](../scripts/train_peak_ssl.py) (`--mode finetune`)

Stage 2 initializes from `peak_ssl_best.pt` and adapts the pretrained representation to dense non-Gaussian boundary segmentation, co-eluting apex detection, and learned peak quality using a **mixed training set**:

1. **Synthetic Non-Gaussian Ground Truth (12,000 train / 2,000 val windows)** (`generate_synthetic_eic_samples`):
   - Exact pixel-level masks, apex heatmaps, and true areas across Orbitrap (zero-cutoff noise), Q-TOF, and timsTOF metrologies ($\text{FWHM}_0 \in [1.5, 18]\text{ s}$):
     - **25% hard negatives**: Orbitrap zero-cutoff grass, single-run electronic spikes, continuous flat solvent/plasticizer bleed, erratic high-$\Delta\text{ppm}$ noise.
     - **~35% single peaks**: bi-Gaussian, heavy exponential HILIC tailing (`tailing_emg`), fronting, detector-saturated overloaded flat-tops, low-SNR (SNR 4–10), and sparse case-only biomarkers (20–40% presence).
     - **~40% co-eluting clusters**: 2- and 3-peak overlapping isomers/shoulders separated by $0.8\text{–}2.8\,\text{FWHM}_0$ with realistic isobaric $\Delta\text{ppm}$ step jumps.
2. **Real DDA-MS2 / Tight-QC Pseudo-Labels (40,905 train / 11,353 val windows across 66 SSL studies)** (`extract_peak_real_pseudolabels.py`):
   - Bridges the synthetic-to-real domain gap **without manual labeling** and without copying noisy heuristics:
     - **Confirmed positives**: ONLY peaks independently verified by (a) a real **DDA-MS2 precursor trigger** within $10\text{ ppm}$ and $1.0\,\text{FWHM}_0$, OR (b) ultra-tight **Pooled-QC reproducibility** ($\text{CV} \le 15\%$, completeness $\ge 80\%$, $\text{SNR} \ge 12$, `mz_stability >= 0.85`). Windows containing unverified bright neighbors are discarded so real peaks are never mislabeled as background.
     - **Confirmed negatives**: Real baseline grass, flat continuous solvent bleed, and single-run spikes.
3. **Multi-Task Fine-Tuning Loss (`peak_finetune_loss`)**:
   $$\mathcal{L}_{\text{FT}} = 1.0\left(\mathcal{L}_{\text{BCE}}(\hat{m}, m) + 0.5\,\mathcal{L}_{\text{SoftDice}}(\hat{m}, m)\right) + 1.5\,\mathcal{L}_{\text{wBCE}}(\hat{a}, a) + 0.8\,\mathcal{L}_{\text{BCE}}(\hat{q}, y_{\text{real}})$$
   where $\mathcal{L}_{\text{wBCE}}$ weights positive apex frames by $1 + 8 \cdot a(t)$ so sharp apexes are not drowned out by background bins.
4. **Optimization & Regularization**:
   - **Discriminative learning rate** (`backbone_lr_scale = 0.25`): heads train at `5e-4`, SSL-pretrained backbone at `1.25e-4` (preserving real-data SSL representations while adapting boundaries cleanly).
   - `20` epochs, `batch_size = 256`, `AdamW` (`weight_decay = 1e-2`), cosine LR schedule, gradient clipping (`1.0`), **50% random horizontal flip** (reverses tailing $\leftrightarrow$ fronting symmetrically), and **50% categorical modality dropout**.
   - Model selection evaluates **strictly metadata-free** (`analyzer=chrom=polarity=0`) on `0.5 · syn_mask_IoU + 0.5 · real_mask_IoU` (converges to `syn_iou ~ 0.90`, `real_iou ~ 0.87`, `qual_acc > 0.998`).

---

### Stage 3: Semi-Supervised Training of `CohortMassGATNet`
**Script**: [`scripts/train_cohort_gat.py`](../scripts/train_cohort_gat.py)

With `ChromaFMPeakNet` frozen at its Stage 2 checkpoint (`peak_ft_best.pt`), `CohortMassGATNet` (~95k params) is trained on a mix of **semi-supervised real cohort chemical graphs** (extracted strictly from the 375 SSL studies) and **8,000 synthetic 4-regime chemical components**:

1. **Real Semi-Supervised Chemical Graphs (`_extract_real_gat_graphs`)**:
   - Extracts candidate peaks permissively using `peak_ft_best.pt` on QC+DDA SSL units and builds their cohort chemical graphs.
   - **High-precision node anchors** (ambiguous nodes are masked out with `node_labeled = False` so the model never learns from uncertain labels):
     - **Positives ($y_v = 1$)**: DDA-MS2 hit ($\text{SNR} \ge 4$) OR tight Pooled-QC reproducibility ($\text{comp} \ge 80\%$, $\text{CV} \le 16\%$, $\text{SNR} \ge 8$, `mz_stab >= 0.80`).
     - **$^{13}\text{C}$ Isotope Rescue Propagation**: Any $^{13}\text{C}$ partner of a confirmed positive with `shape_corr >= 0.72`, `abund_corr >= 0.72`, and `iso_plausibility >= 0.45` is promoted to a labeled positive (`node_y = 1`, `edge_y = 1`), explicitly teaching GAT to rescue weak real isotopes via message passing!
     - **Hard negatives ($y_v = 0$)**: Non-MS2 candidates with unreproducible QCs ($\text{comp} \le 25\%$, or $\text{CV} \ge 55\%$, or `mz_stab < 0.55` & $\text{CV} \ge 35\%$).
   - **Per-study sanitization & balancing**: Drops broken-QC studies (`pos_frac < 0.25`) and caps labeled nodes per study ($\le 2{,}500$ pos / $\le 2{,}500$ neg) so no single dense study dominates the gradient.
2. **Synthetic 4-Regime Chemical Graphs (`generate_synthetic_cohort_graphs`)**:
   - 8,000 training / 1,500 validation components covering true-only components (with weak isotopes/adducts), noise-only components, mixed true + accidental noise components, and isolated true/noise singletons.
3. **Joint Semi-Supervised + Consistency Loss (`cohort_gat_loss`, MassGAT Eq. 2)**:
   $$\mathcal{L}_{\text{GAT}} = 1.0\,\mathcal{L}_{\text{node}}^{\text{masked}} + 0.8\,\mathcal{L}_{\text{edge}}^{\text{masked}} + 0.6\,\mathcal{L}_{\text{comp}}^{\text{masked}} + 0.4\,\big(\mathcal{L}_{\text{cons}}^{\text{edge}} + \mathcal{L}_{\text{cons}}^{\text{comp}}\big)$$
   where the unlabeled-aware consistency terms enforce physical coherence across **all** nodes, edges, and components:
   $$\mathcal{L}_{\text{cons}}^{\text{edge}} = \mathbb{E}_e\!\left[\text{ReLU}\!\left(p_e - \min(p_u, p_v)\right)^2\right], \qquad \mathcal{L}_{\text{cons}}^{\text{comp}} = \mathbb{E}_c\!\left[\left(p_c - \max_{v \in c} p_v\right)^2\right]$$
4. **Anti-Shortcut Feature Regularization**:
   - During training, `presence_frac` (node feature 37) is perturbed with $\mathcal{N}(0, 0.25)$ noise and masked to `0.5` with 35% probability so GAT does **not** penalize real sparse case-only biomarkers.
   - `log_mz` (node feature 32) receives $\mathcal{N}(0, 0.15)$ jitter to prevent memorizing study-specific lipid/metabolite $m/z$ ranges.
   - Trained for `40` epochs with `AdamW` (`lr = 1e-3`, `weight_decay = 1e-2`) and cosine annealing (~20 seconds on a single L4 GPU).

---

## 3. Production Checkpoints, Complexity & Key References

| Component | Params | Training Data | Training Time (1× L4) | Production S3 Checkpoint |
| :--- | ---: | :--- | ---: | :--- |
| **Stage 1 SSL (`ChromaFMPeakNet`)** | `0.81M` | 573k unlabeled windows (375 studies) | ~35 min (12 ep) | `s3://.../checkpoints/peak_ssl_v2/peak_ssl_best.pt` |
| **Stage 2 Mixed FT (`ChromaFMPeakNet`)** | `0.81M` | 12k synthetic + 52k real pseudo-labels | ~3 min (20 ep) | `s3://.../checkpoints/peak_ft_ssl_mixed_v2/peak_ft_best.pt` |
| **Stage 3 (`CohortMassGATNet`)** | `~95k` | Semi-sup real graphs + 8k syn comps | ~20 sec (40 ep) | `s3://.../checkpoints/cohort_gat_v3/cohort_gat_best.pt` |

### Related Documentation & Benchmarks
- Classic Physics-Only Phase 1 Architecture: [`docs/03_phase1_feature_extractor.md`](03_phase1_feature_extractor.md)
- Publication-Grade 4-Pillar Phase 1 Benchmarks (vs `asari`, `MassCube`, `XCMS 4.0`, `ChromaFM-Physics`): [`docs/04_phase1_benchmarks.md`](04_phase1_benchmarks.md)
- Key Implementation Modules:
  - [`src/chromafm/extractor/pipeline.py`](../src/chromafm/extractor/pipeline.py) — end-to-end orchestrator
  - [`src/chromafm/extractor/metrology.py`](../src/chromafm/extractor/metrology.py) — self-calibrating metrology
  - [`src/chromafm/extractor/massgrid.py`](../src/chromafm/extractor/massgrid.py) — order-invariant MassGrid & PCHIP RT warping
  - [`src/chromafm/extractor/grouping.py`](../src/chromafm/extractor/grouping.py) — $O(N \log N)$ cohort chemical graph & neutral-mass regression
  - [`src/chromafm/peak_ssl/features.py`](../src/chromafm/peak_ssl/features.py) — 7-channel dimensionless EIC windows, Numba kernels & synthetic generator
  - [`src/chromafm/peak_ssl/model.py`](../src/chromafm/peak_ssl/model.py) — `ChromaFMPeakNet`, SSL/FT losses & exact physics decoding
  - [`src/chromafm/peak_ssl/gat.py`](../src/chromafm/peak_ssl/gat.py) — `CohortMassGATNet`, chunked inference & singleton safeguard
