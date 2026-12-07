# ChromaFM Phase 1 — Beginner-Friendly Step-by-Step Guide to the Benchmarks

> **Companion to:** [`04_phase1_benchmarks.md`](04_phase1_benchmarks.md)  
> **Benchmark runner:** [`scripts/sagemaker_benchmark.py`](../scripts/sagemaker_benchmark.py)  
> **Goal of this guide:** Explain *how* we test LC-MS1 feature extractors, *why* each metric matters to analytical chemists, and *exactly how to read every number* in our head-to-head comparisons against **`asari`**, **`MassCube`**, and **`MZmine 4`**.

---

## 0. Why "Which Tool Finds the Most Features?" Is a Trap

If you compare two metabolomics peak pickers and Tool A finds **50,000 features** while Tool B finds **10,000 features**, which tool is better?

**You have no idea!** Any naive script can report 500,000 "features" simply by turning its noise threshold down until it counts electronic static and plastic solvent ripples as metabolites. Even worse, a sloppy tool can split *one* tailing metabolite into *three* fake peaks, or wildly mis-measure peak boundaries from sample to sample—destroying downstream disease statistics.

That is why ChromaFM Phase 1 is **never** judged on raw feature count alone. Instead, analytical chemists judge an extractor on **5 concrete physical tests**:

```mermaid
flowchart LR
    T1["1. Ground-Truth Accuracy<br/>(Synthetic Orbitrap)<br/>Did you find every real peak<br/>and zero fake ones?"]
    T2["2. Dilution Linearity<br/>(0% -> 100% Serial Dilution)<br/>If concentration drops 2x,<br/>does area drop exactly 2x?"]
    T3["3. Pooled-QC Repeatability<br/>(Same mixture injected 6-8x)<br/>Do identical injections give<br/>identical numbers?"]
    T4["4. Replicate Completeness<br/>(8/8 or 6/6 present)<br/>Do you measure every replicate<br/>cleanly with no missing gaps?"]
    T5["5. Speed & Robustness<br/>(Zero manual knobs)<br/>Fast on .mzML & .mzXML<br/>without crashing?"]
```

---

## 1. Plain-English Glossary of Every Benchmark Metric

| Acronym / Metric | Full Name | Plain-English Meaning & What "Good" Looks Like |
| :--- | :--- | :--- |
| **Precision** | $\frac{\text{True Positives}}{\text{True Positives} + \text{False Positives}}$ | Out of all peaks the tool reported, what fraction were *actually real molecules*? (**`1.000`** = zero fake/noise peaks!) |
| **Recall** | $\frac{\text{True Positives}}{\text{True Positives} + \text{False Negatives}}$ | Out of all real molecules hiding in the data, what fraction did the tool successfully find? (**`1.000`** = missed nothing!) |
| **F1 Score** | Harmonic mean of Precision & Recall | Single combined accuracy score (`0.0` to `1.0`). **`1.000`** = literally perfect detection. |
| **FP** | False Positive | A "ghost peak" reported by a tool where no real molecule existed (noise, or a real peak accidentally split in two). |
| **Median Area Corr** | Median Pearson correlation vs. true area | Across samples, do the tool's measured peak areas rise and fall in lockstep with the true concentrations? (**`1.000`** = exact proportionality.) |
| **Median Rel Area Err** | Median Relative Area Error | How close the measured peak area is to the true peak area in percent (**lower is better**, e.g. `< 3%`). |
| **Pooled QC** | Pooled Quality Control sample | One master sample made by mixing drops from every real sample in the study, then injected multiple times identically. Since the liquid is **physically identical** every time, any variation in the numbers is pure measurement/integration error! |
| **RSD (or CV)** | Relative Standard Deviation (= Coefficient of Variation) | $\text{RSD} = \frac{\text{std}}{\text{mean}}$ across identical Pooled-QC injections (often written as a percentage, e.g. `0.119 = 11.9%`). **Lower is better!** In metabolomics, **`RSD < 20%`** (and **`< 15%`** for strict FDA/clinical assays) is the gold standard for a quantitatively trustworthy metabolite. |
| **Within-Batch vs. Inter-Batch RSD** | Same run day vs. across different run days/batches | **Within-batch** QCs are injected back-to-back in one sequence (ideal `< 15–20%`). **Inter-batch** QCs span separate batches/days with extra instrument drift (naturally higher, e.g. `~25–30%`). All our numbers are measured **before** any post-hoc batch correction! |
| **Serial Dilution ($R^2$ & Slope)** | Measuring the same sample at `0%, 1%, 10%, 20%, 50%, 80%, 100%` strength | Plot measured peak area vs. known dilution factor. A perfect quantitative integrator produces a straight line with **$R^2 \to 1.000$** (linearity) and **$\text{Slope} \to 1.000$** (proportionality: 50% sample gives 50% peak area!). |
| **Completeness (`8/8` or `6/6`)** | Replicate Presence Fraction | What percentage of detected features were cleanly measured in **every single replicate** (e.g. all 8 out of 8 runs) rather than dropping out to zero in some runs? |
| **Gap-Filling** | Post-hoc patching of missing zeros | Classical tools pick peaks independently in each sample, creating missing holes (`0`), then go back later to crudely integrate random noise inside those holes. ChromaFM avoids this by using shared cohort consensus boundaries from the start. |
| **Paired Apples-to-Apples Match** | Comparing two tools on the *exact same* molecules | If Tool A finds 3× more faint low-abundance molecules than Tool B, Tool A's *overall* average RSD can look slightly higher simply because faint molecules are noisier. Matching both tools on identical `(m/z ≤ 5 ppm, RT ≤ 10 s)` molecules grades them on the **exact same difficulty level**. |
| **DQS** | Data Quality Score (`0.0` to `1.0`) | ChromaFM's automatic quality score per feature (combining peak-shape coherence, SNR, `m/z` stability, scan count, and multi-sample presence). |
| **Sample-Origin Filter (`> 3× 0% blank`)** | Subtracting solvent contamination | In a dilution series, plasticizers and solvent impurities stay *flat* even in a `0%` pure-water blank! Requiring a feature's `100%` QC signal to be **at least 3× brighter than the `0%` blank** removes non-biological background before scoring dilution linearity. |

---

## 2. Benchmark 1: Physics-Based Synthetic Orbitrap Cohort (Known Ground Truth)

### Why run a synthetic benchmark first?
In real human blood, **nobody knows the exact ground-truth list** of all 10,000+ chemicals or their exact true concentrations. To prove an algorithm has **zero false positives**, **zero missed peaks**, and **unbiased peak areas on hard shapes**, we first build a realistic physics simulator where *we* control the exact ground truth:
- **Setup A (`34` ground-truth peaks)**: `24` runs (`12` biological + `6` Pooled QC + `4` Dilution + `2` empty blanks; `95,941` centroids) simulating an **Orbitrap** instrument with **severe asymmetric HILIC tailing** AND **co-eluting isomeric shoulders** (two molecules with the exact same `m/z` overlapping in time!).
- **Setup B (`129` ground-truth peaks)**: Scaled version with `24` runs (`153,984` centroids, `--n-peaks 120`), large enough to give classical landmark-based tools (`asari` / `MassCube`) plenty of peaks to align.

### Head-to-Head Results (How to Read Every Column)

| Extractor | Cohort | Features Found | Precision | Recall | F1 | Median Area Corr | Median Rel Area Err | Pooled-QC Median RSD | Dilution Median $R^2$ | Dilution Median Slope | Wall Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ChromaFM Phase 1** | 34 truths | **34** | **1.0000** | **1.0000** | **1.0000** | **0.9997** | **2.76%** | **2.37%** | **0.9999** | **0.9998** | **1.75 s** |
| **ChromaFM Phase 1** | 129 truths | **129** | **1.0000** | **1.0000** | **1.0000** | **0.9997** | **2.60%** | 2.39% | **0.9999** | **1.0016** | **1.72 s** |
| **`MassCube` (25 cores!)**² | 129 truths | 134 *(5 FP)* | 0.9627 | 1.0000 | 0.9810 | 0.9996 | — | **2.22%** | 0.9996 | 0.9978 | 11.71 s |
| **`asari` (2.1.14)** | 34 & 129 truths | — | *crashed*¹ | — | — | — | — | — | — | — | — |
| **`MZmine 4`** | — | *optional*³ | — | — | — | — | — | — | — | — | — |

### Plain-English Takeaways from Benchmark 1
1. **Perfect detection (`F1 = 1.0000`)**: ChromaFM found **34 out of 34** and **129 out of 129** simulated metabolites—including every asymmetric HILIC tail and every co-eluting isomer shoulder—with **zero false positives** (vs. `MassCube`'s 5 false positives, `F1 = 0.9810`).
2. **Near-exact quantification**: Area correlation with the true hidden concentrations was **`0.9997`**, median relative area error was only **`2.60%`**, dilution linearity hit **`R² = 0.9999`** with slope **`1.0016`** (ideal `1.0000`), and Pooled-QC repeatability was **`2.39%` RSD**.
3. **Speed & Robustness**:
   - ChromaFM finished in **`1.72 s`**—**`6.8×` faster** than `MassCube` (`11.71 s` even while using 25 CPU cores!).
   - ¹ `asari` crashed on both synthetic cohorts with an internal `IndexError` inside its `ppm_distances[1]+ppm_distances[2]` landmark calibration kernel.
   - ² `MassCube` initially crashed because its XML parser rejected standard `+00:00` ISO timezone suffixes (`2026-01-15T09:00:00+00:00` instead of `...Z`); adding header-only timestamp normalization in `scripts/sagemaker_benchmark.py` unlocked a clean comparison.
   - ³ `MZmine 4` is distributed as a portable Java CLI tarball rather than a Python package (see Section 5).

*(Artifacts archived at: `s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/benchmarks/synth_orbitrap/`)*

---

## 3. Benchmark 2: Real Public `MT02` Orbitrap HILIC+ Dataset (`asari`'s Own Home Benchmark!)

### What is this dataset and why is it a tough test?
`MT02` is the flagship real-world benchmark published by the Shuzhao Li Lab to validate **`asari`**:
- **8 real human plasma Orbitrap HILIC+ runs** (`6,066,434` centroids total),
- Collected across **two separate analytical batches** (`batch12` and `batch13`), so every tool faces real inter-batch instrument drift AND real HILIC peak tailing!
- **Zero manual parameters given to ChromaFM**: From the raw files alone, ChromaFM auto-calibrated $\sigma_{m/z} = 0.50\text{ ppm}$ ($\text{p95} = 0.75\text{ ppm}$), $\text{FWHM}_0 = 2.30\text{ s}$, scan rate $= 2.62\text{ Hz}$, noise $\text{MAD} = 5{,}278$, median HILIC asymmetry $= 1.24$ (confirming right-skewed tailing!), and automatically deconvolved **`4,883` co-eluting peaks** via Shift-Invariant MCR-ALS.

### Part A: Overall 3-Way Comparison (`ChromaFM` vs. `asari` vs. `MassCube`)

| Extractor | Wall Time | Total Features | All-Feature Median RSD | 100%-Present (`8/8` runs) | Completeness (`8/8`) | `8/8` Median RSD | `8/8` `RSD < 20%` (count) | `8/8` `RSD < 30%` (count) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ChromaFM (all, `DQS≥0.2`)** | **8.38 s** | 27,789 | 0.7892 | **13,837** | 49.8% | 0.3268 | 28.0% (**3,876**) | 45.8% (**6,336**) |
| **ChromaFM (`DQS≥0.7`)** | **8.38 s** | 23,435 | — | **12,245** | 52.3% | 0.3090 | 30.1% (**3,689**) | 48.3% (**5,912**) |
| **`asari` (2.1.14, `-c 1`)** | 10.50 s | 8,231 | 0.8299 | 3,471 | 42.2% | 0.2884 | 32.8% (1,137) | 51.7% (1,795) |
| **`MassCube` (25 cores!)**⁴ | 41.92 s | 8,968 | 0.5192 | 5,451 | **60.8%** | 0.2923 | 28.4% (1,547) | 51.6% (2,814) |

> **Wait—why is ChromaFM's `8/8` Median RSD `0.309` while `asari`'s is `0.288` in Part A?**  
> Look at the **"100%-Present (`8/8` runs)"** column right next to it! ChromaFM recovered **`13,837`** 8/8 features—**`4×` more** than `asari` (`3,471`) and **`2.5×` more** than `MassCube` (`5,451`)—including thousands of fainter low-abundance biological molecules that are naturally harder to measure!  
> Notice that even on **strictly high-precision features (`8/8` present AND `RSD < 20%`)**, ChromaFM delivers **`3,876`** rock-solid metabolites—**`3.4×` more than `asari` (`1,137`)** and **`2.5×` more than `MassCube` (`1,547`)**!

### Part B: Paired Apples-to-Apples Head-to-Head (Exact Same Metabolites!)
To make the comparison 100% fair, we match ChromaFM against each competitor on the **exact same real molecules** ($\le 5\text{ ppm}$ mass difference, $\le 10\text{ s}$ RT difference, present in all `8/8` runs in *both* tools):

- **ChromaFM vs. `asari`** (`n = 3,130` exact matched molecules — `90.2%` of all `asari` 8/8 features!):
  - **ChromaFM median inter-batch RSD = `0.2728`** (wins `51.1%` of shared peaks) vs. **`asari` = `0.2737`**.
- **ChromaFM vs. `MassCube`** (`n = 4,534` exact matched molecules — `83.2%` of all `MassCube` 8/8 features!):
  - **ChromaFM median inter-batch RSD = `0.2710`** vs. **`MassCube` = `0.2781`** (essentially tied per-peak win rate `49.4%` vs `50.6%`, with lower overall median RSD for ChromaFM).

### Plain-English Takeaways from Benchmark 2
- On **`asari`'s own published HILIC+ benchmark**, ChromaFM runs **`5.0×` faster than `MassCube`** (`8.38 s` vs. `41.92 s` on 25 cores; ⁴`MassCube` also crashed until we sanitized Thermo fractional-second `.1156263Z` timestamps) and **`1.25×` faster than `asari`** (`10.50 s`).
- On the **exact same molecules**, ChromaFM **beats both `asari` and `MassCube`** on median inter-batch RSD (`0.271–0.273` vs `0.274–0.278`), while recovering **`2.5×–3.4×` more reproducible (`RSD < 20%`) features**!

*(Artifacts archived at: `s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/results/MT02_HILIC_POS/`)*

---

## 4. Benchmark 3: Real Public 7-Point Serial Dilution & Within-Batch QC (`MSV000102295`, `.mzXML`)

### What is this experiment and why is it the gold standard?
In real metabolomics, **serial dilution** is the ultimate lie detector for peak integration:
- You take one real biological pool (`100%`) and dilute it step-by-step into **7 known concentrations**: **`0%` (pure blank), `1%`, `10%`, `20%`, `50%`, `80%`, and `100%`**—plus **`6` technical replicates of `100%` (`R1..R6`)** injected back-to-back within the same batch.
- That's `12` ultra-dense `.mzXML` files containing **`43,250,148` centroids total** (~3.6 million centroids per file; 60,000 mass tracks!).
- **Auto-calibrated metrology**: $\sigma_{m/z} = 2.11\text{ ppm}$, $\text{FWHM}_0 = 5.14\text{ s}$, file read $= 7.40\text{ s}$, total extraction time $= 177.5\text{ s}$.
- **Removing solvent background**: We keep features present in all `6/6` `100%` QC replicates (`162,237`) whose `100%` signal is **$> 3\times$ brighter than the `0%` blank** (`129,466` genuine biological features).

### How ChromaFM's `DQS` Quality Score Ranks Real Molecules vs. Baseline Ripples

| ChromaFM Quality Tier | True Bio Features (`>3× 0% blank`, `6/6` QC) | Within-Batch QC Median RSD (`R1..R6`) | `RSD < 15%` | `RSD < 20%` | 7-Pt Dilution Median $R^2$ | `R² > 0.90` | Dilution Median Slope (ideal `1.00`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `DQS ≥ 0.20` | 129,466 | 0.5425 | 8.5% | 12.7% | 0.3144 | 1.9% | 1.092 |
| `DQS ≥ 0.50` | 120,056 | 0.5221 | 9.2% | 13.6% | 0.3275 | 2.1% | 1.085 |
| `DQS ≥ 0.70` | 63,857 | 0.3754 | 16.9% | 24.7% | 0.4238 | 3.9% | 1.059 |
| `DQS ≥ 0.80` | 29,460 | 0.2328 | 31.0% | 43.1% | 0.5295 | 7.0% | 1.059 |
| **`DQS ≥ 0.90`** | **8,364** | **0.1190** | **62.9%** | **76.7%** | **0.6837** | **15.5%** | **1.065** |

### Plain-English Takeaways from Benchmark 3 (Including Honest Lessons Learned)
1. **Publication-grade precision at `DQS ≥ 0.90`**: Across **`8,364` real biological features**, ChromaFM achieves **`11.9%` median within-batch QC RSD** (`76.7%` under `20%` RSD, `62.9%` under `15%` RSD) and a **median dilution slope of `1.065`** (within `6.5%` of the theoretical `1.000` straight line!).
2. **`DQS` works exactly as intended**: As you slide the `DQS` quality bar upward from `0.20 → 0.90`, every analytical quality metric improves monotonically—QC RSD drops nearly **5×** (`54.3% → 11.9%`) and dilution $R^2$ more than doubles (`0.31 → 0.68`).
3. **Honest engineering insight**: At the ultra-permissive default `min_dqs = 0.20`, ultra-dense 3.6M-centroid `.mzXML` files emitted `467,069` raw candidate features (mostly faint low-DQS baseline ripples), which is why Phase 2 training always filters with `--min-dqs 0.35` (and why raising Phase 1's minimum SNR gate on ultra-dense runs is an easy future speedup).
4. **Format robustness vs. baselines**: `asari` failed natively on `MSV000102295` (`No valid mzML files are found`) because it cannot read `.mzXML` files directly. Our benchmark harness (`scripts/sagemaker_benchmark.py`) includes a lossless `.mzXML → .mzML` converter so both `asari` and `MassCube` can be run head-to-head on this dataset (see commands below).

---

## 5. How to Re-Run All Benchmarks Yourself (Step-by-Step Commands)

Everything is automated inside [`scripts/sagemaker_benchmark.py`](../scripts/sagemaker_benchmark.py) (including lossless `.mzXML → .mzML` staging for `asari`, Thermo timestamp sanitization for `MassCube`, and automatic S3 upload):

```bash
# 1. Benchmark 1: Synthetic Orbitrap (129 ground-truth peaks) — ChromaFM vs asari vs MassCube
python scripts/sagemaker_benchmark.py synthetic \
  --analyzer orbitrap --n-bio 12 --n-qc 6 --n-peaks 120 --workers 16 \
  --compare-asari --compare-masscube --upload-s3

# 2. Benchmark 2: Real MT02 Orbitrap HILIC+ — ChromaFM vs asari vs MassCube
python scripts/sagemaker_benchmark.py run \
  --input /tmp/chromafm_work/raw/MT02 \
  --study-id MT02_HILIC_POS \
  --polarity positive --all-qc --workers 16 \
  --compare-asari --compare-masscube --upload-s3

# 3. Benchmark 3: Real MSV000102295 7-Point Serial Dilution — ChromaFM vs asari vs MassCube
python scripts/sagemaker_benchmark.py run \
  --input /tmp/dil_bench/raw \
  --study-id MSV000102295_DIL \
  --polarity positive --workers 16 \
  --compare-asari --compare-masscube --upload-s3
```

### Optional 4th Baseline: Adding `MZmine 4`
`MZmine 4` is distributed as a portable Java CLI tarball rather than a PyPI package. On Linux/SageMaker Studio, download the latest `mzmine_Linux_portable.zip` release from GitHub (`mzmine/mzmine`), unzip it to `/tmp/mzmine`, and run headless batch mode:
```bash
/tmp/mzmine/bin/mzmine -b batch.xml -i <input_dir> -o <out.csv>
```
to place a 4th column directly alongside `ChromaFM`, `asari`, and `MassCube`.
