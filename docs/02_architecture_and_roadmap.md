# 02 — ChromaFM Architecture & From-Scratch Execution Roadmap

This document specifies the three-phase engineering and research plan for **ChromaFM**, curated **100% from scratch** across global public LC-HRMS repositories for maximum multi-instrument, multi-column, multi-polarity generalizability.

---

## Phase 0 — Global From-Scratch Public LC-HRMS Corpus Curation (`chromafm.corpus`)

### 1. Public Universe & Realistic Attrition Yield

As of late 2026, **Pan-ReDU** indexes **~1.42 million public mass spectrometry files** across **~8,038 datasets** and **~9,945 taxa**, spanning four primary repositories:

| Repository | Indexed Files | Native Metadata Format | Primary Value |
| :--- | :--- | :--- | :--- |
| **MetaboLights (EMBL-EBI)** | ~623k in Pan-ReDU (~758k public files / 3,396 open studies / ~348 TB) | **ISA-Tab** (`i_`, `s_`, `a_` tables) | Best sample-to-multi-assay linking (`RP-Pos`/`RP-Neg`/`HILIC` on the same biological extract). |
| **Metabolomics Workbench (NMDR)** | ~509k files | **mwTab** (`ST` studies → multiple `AN` analyses) | Large clinical human cohorts (plasma, serum, urine) with demographic/disease factors. |
| **GNPS / MassIVE** | ~281k files | **ReDU** controlled vocabularies + `ATTRIBUTE_` | Highest density of **embedded DDA MS2 spectra**, environmental/microbial/natural product diversity. |
| **NORMAN / DSFP** | ~13k files | NORMAN NTS schema | Environmental non-target screening & diverse xenobiotics. |

**Curation Attrition Funnel:**
1. **Start**: ~1.42M–1.6M public MS files (~400–600 TB).
2. **Modality & Format Filter**: Retain untargeted LC-HRMS (`Orbitrap`, `Q-TOF`, `timsTOF`, `FT-ICR`); drop GC-MS, NMR, MALDI imaging, triple-quad MRM, and MS2-only `.mgf` → **~750k–900k runs**.
3. **Integrity & Study Size Filter**: Valid centroided MS1 scans, monotonic RT axis, $\ge 5$ runs/study → **~550k–700k runs (~3,500–5,000 studies)**.
4. **Role Partitioning (Keep ALL roles with explicit tags!)**:
   * **Biological Samples**: ~450k–580k runs (primary FM corpus)
   * **Pooled QCs & Technical Replicates**: ~60k–90k runs (batch-invariance & drift supervision)
   * **Blanks, Washes & Dilution Series**: ~40k–60k runs (extractor ground truth & noise masking)
5. **Streaming Storage Budget**: Raw `mzML` (~150–250 TB) is streamed **study-by-study** → Phase 1 extracts consensus feature tables + 32-pt EIC patches + paired MS2 embeddings → compact Parquet/Zarr corpus (**~2–5 TB total**).

### 2. Four-Layer Metadata Taxonomy & Pretraining Supervision Map

| Metadata Layer | Sources & Exact Fields | Pretraining Role (Phase 1 & Phase 2) |
| :--- | :--- | :--- |
| **1. `mzML` PSI-MS Headers** *(~100% coverage)* | Instrument model, analyzer type (Orbitrap/TOF), polarity (`+`/`-`), resolution, `startTimeStamp` (exact injection order), scan rate. | **Phase 1**: Analyzer-aware $\sigma_{m/z}(m/z, I)$ self-calibration & drift tracking.<br/>**Phase 2**: Modality conditioning tokens; injection-order invariance. |
| **2. Embedded DDA / DIA MS2** *(~40–60% of runs)* | Precursor $m/z$, RT, collision energy, fragment spectrum inside the same `mzML`. | **Phase 2**: Encode with a frozen MS2 foundation model (**`DreaMS`**) during extraction. Links identical molecules across disparate studies/columns as **ground-truth cross-study MS1 feature pairs**—while keeping inference 100% MS1-only! |
| **3. Experimental Design & Multi-Method Twins** | ISA-Tab `Sample Name` across assays, MW `ST`→`AN`, ReDU `SampleTypeSub1`, filename parsers (`QC`, `Pool`, `Blank`, `Dil`, `SRM1950`). | **Same-sample multi-method twins** (`RP-Pos` ↔ `RP-Neg` ↔ `HILIC`): CLIP-style cross-method sample contrastive loss.<br/>**Pooled QCs & NIST SRM 1950**: Cross-study biological anchor & batch-invariance loss.<br/>**Blanks & Dilution Series**: Phase 1 self-supervised quantitative ground truth. |
| **4. Harmonized Biological Ontologies** | Pan-ReDU / ISA-Tab / mwTab: `NCBITaxon`, `UBERON` (biofluid/tissue), `DOID` (disease), `BiologicalSex`, `LifeStage`/`Age`, `ChromatographyAndPhase`. | **Phase 2**: Multi-task ontology heads. **Mandatory guardrail**: compute disease losses **strictly within studies** (cases vs. controls in the same study/batch) to eliminate study-ID shortcut learning. |

---

## Phase 1 — Automatic, Parameter-Free, Non-Gaussian Consensus Extractor (`chromafm.extractor`)

```mermaid
flowchart TD
    I["Study mzML Files (N runs)<br/>+ Auto-Detected Roles (Bio / QC / Blank) & Injection Order"] --> M1["1. Self-Calibrating Metrology (metrology.py)<br/>Estimate σ_mz(m/z, I), local MAD noise,<br/>and landmark FWHM_0(t)"]
    M1 --> M2["2. MassGrid & Global Nonlinear RT Warping (massgrid.py)<br/>m/z-first mass tracks + robust B-spline / GPR warping<br/>on persistent endogenous landmarks"]
    M2 --> M3["3. 2D Cohort EIC Tensor Construction<br/>Per m/z track: X ∈ R^(N × T)<br/>resampled in dimensionless time u = t / FWHM_0"]
    M3 --> M4["4. Non-Gaussian Consensus Segmentation (consensus.py)<br/>Scale-normalized Cohort U-Net/CNN on<br/>[QC, p50, p90, max, Δm/z_stability]"]
    M4 --> M5{"Complex / Overlapping<br/>or Skewed Window?"}
    M5 -- "Isolated Peak" --> M6A["Micro-Shift Consensus Integration<br/>Optimize per-sample δ_i (±0.5 FWHM_0) to consensus h(t)<br/>→ baseline-corrected area"]
    M5 -- "Co-eluting / Severe Tailing" --> M6B["Local Shift-Invariant NMF / MCR-ALS<br/>X_i(t) ≈ Σ w_ik · h_k(t - δ_ik) + b_i(t)<br/>(Free-form non-Gaussian h_k + exact consensus w_ik)"]
    M6A --> M7["5. Isotope/Adduct Grouping (grouping.py)<br/>+ Paired DDA MS2 Extraction (DreaMS hook)"]
    M6B --> M7
    M7 --> M8["Outputs: Consensus Feature Table + DQS Uncertainty<br/>+ 32-pt EIC Patches + HTML Visual Audit (diagnostics.py)"]
```

### Phase 1 Validation Benchmark (`chromafm.benchmarks`)
Benchmark against **MZmine 4 (`Local Minimum` & `ADAP`)**, **`asari`**, **`MassCube`**, and **`qAlgorithms`** across multi-vendor (Orbitrap + Q-TOF) and multi-column (RP + HILIC) public benchmark studies on five objective metrics:
1. **Dilution Series Linearity**: $R^2 > 0.95$ and slope accuracy across known dilution ladders ($1\times \to 1/8\times$).
2. **Pooled QC Reproducibility**: Median RSD / CV across technical QC replicates before any post-hoc normalization.
3. **Integration-Boundary Consistency**: Variance of relative start/end integration offsets across replicate runs.
4. **Asymmetric & Co-eluting Standard Recovery**: F1 and quantitative accuracy on severely tailing HILIC peaks and spiked isomers.
5. **Compute & Auditability**: Runtime/RAM per 100 and 1,000 `mzML` runs + side-by-side interactive EIC audit HTML.

---

## Phase 2 — Unified, Alignment-Free LC-MS1 Foundation Model (`chromafm.model`)

### Continuous-Physics Tokenization (`tokenizer.py`)
Each sample is an unordered set of $M$ ($1{,}024\text{--}4{,}096$) high-$DQS$ consensus feature tokens (plus `[CLS_BIO]` and `[MODALITY]` conditioning tokens). Each feature token $j$ combines:
1. **Multi-Scale Fourier Mass Encoding** $e_{\text{mass}}(m/z_j, \text{KMD}_j)$ spanning $10^{-4}\text{ Da}$ to $10^3\text{ Da}$ (preserving 1–5 ppm exact mass and Kendrick mass defect series).
2. **Relative Retention Encoding** $e_{\text{rt}}(\tilde{t}_j)$ via within-run rank-normalized RT or endogenous anchor Retention Index.
3. **Isotope & Adduct Micro-Signature** $e_{\text{iso}}$ ($M+1/M$, $M+2/M$, charge state, co-eluting adduct deltas).
4. **Compact Raw EIC Patch Encoding** $e_{\text{shape}}$ via a lightweight 1D CNN over the 32-point normalized elution profile + $\Delta m/z$ stability + $DQS$.
5. **Within-Study Normalized Abundance** $e_{\text{val}}(v_{s,j})$ (log-intensity standardized against pooled QCs / study distribution).

### Dual-Level Set Transformer & Multi-Task Objectives (`architecture.py`, `losses.py`, `alignment.py`)

```mermaid
flowchart LR
    T["Feature Tokens 1..M"] --> E["Dual-Level Set Transformer<br/>(FlashAttention)"]
    C["[CLS_BIO] + [MODALITY]"] --> E
    E --> H_tok["Contextual Feature Embeddings z_1..z_M"]
    E --> H_cls["Sample Embedding h_bio"]
    H_tok --> L1["L1: Masked Abundance & Mass/RT Modeling"]
    H_tok --> L2["L2: Paired DDA MS2 Distillation (frozen DreaMS)"]
    H_tok --> L3["L3: Cross-Study Feature Contrastive<br/>(MS2 & SRM 1950 anchors)"]
    H_cls --> L4["L4: Same-Sample Multi-Method CLIP<br/>(RP-Pos ↔ RP-Neg ↔ HILIC)"]
    H_cls --> L5["L5: Pooled-QC Invariance + Adversarial Study Erasure"]
    H_cls --> L6["L6: Within-Study Phenotype + Global Tissue/Species Heads"]
```

### Unified Coverage of All 3 Downstream Goals
1. **Phenotype / Clinical Prediction**: Linear probe / LoRA fine-tuning on $h_{\text{bio}}$ (or cross-attention over $z_{1..M}$), evaluated on strictly held-out clinical studies.
2. **Batch-Invariant Sample Embeddings**: Directly enforced on $h_{\text{bio}}$ via Multi-Method Twin CLIP + Pooled-QC invariance + GRL adversarial study erasure; evaluated via scIB-style biological conservation vs. batch-mixing scores (iLISI / cLISI / silhouette).
3. **Cross-Study Feature Matching & Harmonization**: Sinkhorn Optimal Transport (`alignment.py`) combining exact-mass gating with cosine similarity of contextualized feature embeddings $z_j$ across heterogeneous studies—evaluated zero-shot on MS1-only held-out studies that possess hidden MS2 ground-truth annotations.
