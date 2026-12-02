# 01 — LC-MS (MS1-Only) Preprocessing Literature Review & SOTA Analysis

This document captures the domain literature review motivating **ChromaFM**: standard centroided `mzML` preprocessing pipelines, the technical failure modes of classical peak pickers (Gaussian assumptions & inconsistent per-sample integration), modern 2023–2026 breakthroughs, and why raw centroided LC-MS1 foundation models underperform feature-guided representations.

---

## 1. Standard LC-MS1 Preprocessing Pipeline (Centroided `mzML` → Feature Table)

```mermaid
flowchart LR
    A["1. Centroided mzML<br/>(m/z, RT, I)"] --> B["2. EIC / Mass Trace<br/>Construction"]
    B --> C["3. Chromatographic<br/>Peak Picking &<br/>Deconvolution"]
    C --> D["4. Retention Time<br/>Alignment"]
    D --> E["5. Feature<br/>Correspondence<br/>(Grouping)"]
    E --> F["6. Gap Filling &<br/>Re-integration"]
    F --> G["7. Degeneracy Grouping<br/>(Isotopes, Adducts,<br/>In-source Frags)"]
    G --> H["8. QC Filtering &<br/>Drift Normalization"]
```

| Stage | Goal | Dominant Tools & Algorithms | Typical Hand-Tuned Parameters |
| :--- | :--- | :--- | :--- |
| **1. EIC / Mass Trace Building** | Connect centroids with similar $m/z$ across consecutive scans into Extracted Ion Chromatograms (EICs / ROIs / mass tracks). | **MZmine 3/4** (ADAP Chromatogram Builder), **XCMS** (`centWave` ROI detection), **MS-DIAL 4/5**, **OpenMS** (`FeatureFinderMetabo`), **asari** (Mass Tracks), **qAlgorithms** (`qBinning`), **MassCube** (signal clustering). | Mass tolerance (ppm / Da), minimum consecutive scans, minimum intensity threshold. |
| **2. Peak Picking / Deconvolution** | Segment each EIC into discrete chromatographic peaks. | **XCMS** (`centWave` Mexican Hat CWT, `MatchedFilter`), **MZmine 3/4** (`Local Minimum Resolver`, `ADAP Wavelet`), **MS-DIAL** (linear weighted moving average + derivatives), **qAlgorithms** (`qPeaks`), **MassCube** (Gaussian-filter edge detection). | Peak width range (`min/max FWHM`), S/N threshold, prominence/valley ratio, wavelet scale, smoothing window. |
| **3. RT Alignment** | Correct nonlinear chromatographic drift across runs in a cohort. | **XCMS** (`Obiwarp`, `PeakGroups` LOESS), **MZmine 3/4** (`Join Aligner`, `RANSAC`), **asari** (LOWESS on persistent landmark mass tracks), **DeepRTAlign**. | RT window, span/smoothing factor, bin size. |
| **4. Feature Correspondence** | Match the same chemical peak across samples into aligned columns. | **XCMS** (`PeakDensity`), **MZmine 3/4** (`Join Aligner`), **asari** (`MassGrid` $m/z$-first alignment). | Allowed $\Delta m/z$, allowed $\Delta\text{RT}$, minimum fraction of samples. |
| **5. Gap Filling** | Recover missing (`NA`) entries by looking back at raw EICs where a feature wasn't picked. | **XCMS** (`fillChromPeaks`), **MZmine 3/4** (`Peak Finder`, `Same RT and m/z range gap filler`), **asari** (direct raw lookup on composite boundaries). | Search window expansion, noise floor handling. |
| **6. Degeneracy Grouping** | Collapse redundant features originating from the same molecule (`[M+H]+`, `[M+Na]+`, $^{13}\text{C}$ isotopes, in-source fragments). | **CAMERA**, **RAMClustR**, **CliqueMS**, **MZmine 4** (`metaCorrelate` / Ion Identity Networking), **asari** (`khipu`), **MassCube**. | EIC shape correlation threshold, allowed adduct table, mass defect rules. |
| **7. QC & Normalization** | Remove blanks/artifacts and correct injection-order signal drift. | **MetaboAnalystR**, **tidyMass**, **SERRF**, **QC-RLSC**, **metaX**, **WaveICA**. | Pooled QC RSD cutoff, blank fold-change ratio. |

---

## 2. Core Technical Failure Modes of Existing Tools

### 2.1 Rigid Gaussian / Symmetric Peak Assumptions
* **XCMS `centWave`** relies on a symmetric **Mexican Hat (Ricker) wavelet** (second derivative of a Gaussian); **OpenMS `FeatureFinderMetabo`**, **MS-DIAL**, and **MassCube** also incorporate Gaussian-derived filtering/templates. Under HILIC tailing, column overloading ("shark-fin" shapes), fronting, or broad late-eluting peaks, symmetric filters misplace boundaries or split single asymmetric peaks into fake isomers.
* **Non-Gaussian exceptions** each still carry trade-offs:
  * **MZmine `Local Minimum Resolver`**: Non-parametric valley search, fast and visual, but sensitive to noise ripples and hand-tuned thresholds.
  * **`qAlgorithms` (`qPeaks`, Reuschenbach et al., *Anal. Chem.* 2024)**: Parameter-free linearizable asymmetric peak regression with analytical uncertainty scoring ($DQS_{\text{peak}}$), though not natively cohort-composite and still maturing in visualization/alignment.
  * **`ROIMCR`**: Non-parametric MCR-ALS bilinear decomposition, handles arbitrary asymmetry and co-elution, but slow and research-grade.
  * **Deep learning peak pickers (`PeakOnly`, `PeakBot`, `NeatMS`)**: Learn arbitrary shapes from data, but suffer from domain shift across instruments/gradients and lack production cohort UX.

### 2.2 Lack of True Consensus Integration
* Sample-first tools (`XCMS`, `MZmine`, `MS-DIAL`) pick peaks independently per sample, align them, and only gap-fill missing entries. Different samples routinely get different integration windows for the same compound (e.g., clipping a tail in Sample B vs. integrating the full tail in Sample A), injecting severe technical variance into quantitative tables.
* **`asari`** (Li et al., *Nature Communications* 2023) is the major exception: it aligns $m/z$ first (`MassGrid`), corrects RT across the cohort, sums aligned EICs into a **Composite Mass Track**, detects peaks once on the composite map, and projects boundaries back to each sample. However, collapsing into a single summed 1D trace can blur local per-sample RT jitter and still relies on relatively simple prominence/extrema heuristics.

### 2.3 Why an LLM Agent Alone Cannot Fix LC-MS1 Extraction
* Unlike **MS/MS structure elucidation** (a discrete, symbolic, compositional reasoning problem well suited to LLM tool orchestration across `matchms`, GNPS/MoNA, `SIRIUS`, `MetFrag`, `MAGMa`, and `RDKit`), **LC-MS1 feature extraction** is a continuous signal-processing and numerical inverse problem.
* Orchestrating legacy peak pickers with an LLM does not fix Gaussian bias or inconsistent integration; agents are best reserved for **workflow orchestration and visual QC auditing** on top of a mathematically sound extractor.

---

## 3. SOTA Tool Comparison Matrix

| Tool / Method | Year / Venue | Peak Shape Model | Consensus Integration? | Parameter-Free / Auto? | Engineering Maturity & Speed | Key Limitation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **XCMS (`centWave`)** | 2008–2024 (*Anal. Chem.*) | Symmetric Mexican Hat wavelet | No (sample-first + gap-fill) | Manual (or `IPO`/`AutoTuner`/`OptiLCMS`) | Mature, moderate speed | Sensitive to tailing; heavy tuning burden. |
| **MZmine 4 (+ `mzassist`)** | 2023–2025 (*Nat. Biotechnol.*) | Non-parametric (`Local Min`) or `ADAP` | No (sample-first + gap-fill) | Semi-auto (`mzassist`) | **Best-in-class** speed, RAM, visualization | Sample-by-sample integration variance. |
| **MS-DIAL 5** | 2024 (*Nat. Commun.*) | Weighted moving avg + derivatives | No (sample-first + gap-fill) | Semi-manual | Fast, strong for DIA & lipidomics | Symmetric smoothing bias on asymmetric MS1 peaks. |
| **asari** | 2023 (*Nat. Commun.*) | Local extrema + goodness-of-fit | **Yes** (Composite Mass Track) | Largely automatic | **Very fast** Python, scales to 1000s of files | Summed 1D composite blurs local RT jitter. |
| **MassCube** | 2025 (*Nat. Commun.*) | Gaussian-filter edge detection + asymmetry metrics | Partial | High automation, Python-native | **Very fast** (>100 GB Astral on laptop) | Edge detection still uses Gaussian smoothing filter. |
| **qAlgorithms (`qBinning`/`qPeaks`)** | 2024–2025 (*Anal. Chem.*) | **Linearizable asymmetric regression** + $DQS$ | Not cohort-composite natively | **Truly parameter-free** | Fast C++/R | Newer ecosystem; lacks cohort visual audit UI. |
| **PeakOnly / PeakBot** | 2019 / 2022 (*Anal. Chem.*) | **CNN (learned arbitrary shapes)** | No | Learned | Research-grade | Domain shift across instruments/gradients. |
| **NeatMS** | 2021 (*Anal. Chem.*) | **CNN peak quality filter** | No (post-filter) | Pretrained + transfer | Practical add-on | Cannot fix bad upstream boundaries or missed peaks. |

---

## 4. Why Raw Centroided LC-MS1 Foundation Models Underperform Feature Tables

1. **Extreme sparsity & dynamic range**: $10^5\text{--}10^7$ `(m/z, RT, I)` points per file spanning 5–6 orders of magnitude, with $>90\%$ background noise, solvent clusters, and redundant adducts.
2. **Coordinate non-invariance**: Unlike genes in scRNA-seq, `(m/z, RT)` has no universal cross-study coordinate system—retention times shift nonlinearly and even invert elution order across columns and gradients, causing raw-coordinate models to overfit study/batch IDs.
3. **Precision-resolution dilemma**: 2D image rasterization destroys 5 ppm mass resolution (merging distinct isobars), whereas raw point-cloud self-attention fails to scale to $10^6$ centroids or perform accurate scan-to-scan peak area integration.
4. **Physical inductive bias**: Integrating 15–30 scans of an elution curve into a consensus area scalar reduces noise by $\sqrt{N_{\text{scans}}}$ and linearizes concentration response—an inductive bias that raw end-to-end models struggle to rediscover from finite cohorts.
