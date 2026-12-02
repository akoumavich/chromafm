# ChromaFM

**ChromaFM** is a from-scratch, end-to-end research framework for untargeted **LC-MS (MS1-only, centroided `mzML`)** metabolomics built around two tightly coupled pillars:

1. **Phase 1 — Parameter-Free, Non-Gaussian Consensus Feature Extraction (`chromafm.extractor`)**:
   - Eliminates hand-tuned per-study parameters (`ppm`, `peakwidth`, `snthresh`) via data-driven **self-calibrating metrology** directly from raw `mzML` scans.
   - Replaces symmetric Gaussian/wavelet peak assumptions and inconsistent sample-by-sample integration + gap-filling with **2D cohort EIC tensors** ($N_{\text{samples}} \times T_{\text{aligned}}$), **non-Gaussian consensus peak segmentation**, **per-sample micro-shift consensus integration**, and **local Shift-Invariant NMF / MCR-ALS deconvolution** for overlapping or severely tailing peaks.
   - Produces interactive HTML visual EIC audits alongside clean feature tables and compact local EIC patches.

2. **Phase 2 — Unified, Alignment-Free LC-MS1 Foundation Model (`chromafm.model`)**:
   - Built on top of Phase 1 feature tokens + compact local EIC patches (no brittle hard cross-study RT alignment required).
   - Dual-level **Set Transformer** trained across a global, from-scratch public LC-HRMS corpus (~450k–600k biological runs + ~100k–150k paired QCs/blanks/dilutions from Pan-ReDU, MetaboLights, Metabolomics Workbench, MassIVE/GNPS, and NORMAN).
   - Exploits four layers of native metadata during pretraining—including **embedded DDA MS2 spectra** (distilled via frozen MS2 encoders such as `DreaMS`), **same-sample multi-method twins** (`RP-Pos` ↔ `RP-Neg` ↔ `HILIC`), **pooled QCs / NIST SRM 1950**, and **within-study de-confounded biological ontologies**.
   - Simultaneously serves three downstream capabilities:
     1. Cross-cohort **phenotype / clinical prediction**
     2. **Batch- and method-invariant sample embeddings**
     3. **Soft cross-study feature matching & harmonization** in latent token space

---

## Repository Structure

```text
chromafm/
├── AGENTS.md                        # Context & engineering guardrails for AI coding agents
├── README.md
├── pyproject.toml
├── docs/
│   ├── 01_literature_review.md      # SOTA LC-MS1 preprocessing & critique analysis
│   └── 02_architecture_and_roadmap.md  # Corpus curation, Phase 1 extractor, Phase 2 FM design
├── src/chromafm/
│   ├── cli.py                       # CLI entrypoint
│   ├── corpus/                      # Phase 0: From-scratch public corpus harvester & metadata catalog
│   ├── extractor/                   # Phase 1: Self-calibrating non-Gaussian consensus integrator
│   ├── benchmarks/                  # Quantitative benchmarks (dilution linearity, QC CV, vs. MZmine/asari/MassCube/qAlgorithms)
│   └── model/                       # Phase 2: Continuous-token Set Transformer & soft cross-study alignment
└── tests/
```

---

## Documentation

- [01 — Literature Review & SOTA Analysis](docs/01_literature_review.md)
- [02 — From-Scratch Corpus Curation, Phase 1 Extractor & Phase 2 Foundation Model Blueprint](docs/02_architecture_and_roadmap.md)

---

## Quickstart (Development)

```bash
# Using uv (recommended)
uv venv
uv pip install -e ".[dev]"

# Verify CLI and tests
chromafm --help
pytest
```
