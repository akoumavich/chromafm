# AGENTS.md — ChromaFM Project Guide

This repository implements **ChromaFM**: an automatic, parameter-free, non-Gaussian consensus LC-MS1 feature extractor (Phase 1) and a unified LC-MS1 foundation model trained on a from-scratch global public LC-HRMS corpus (Phase 2).

Read `docs/01_literature_review.md` and `docs/02_architecture_and_roadmap.md` before making major architectural changes.

## Core Scientific & Engineering Principles

1. **From-Scratch Generalizability First**:
   - Never hard-code instrument-specific assumptions (Orbitrap vs. Q-TOF vs. timsTOF), polarity assumptions, or chromatography assumptions (RP-C18 vs. HILIC, short vs. long gradients).
   - Every parameter in Phase 1 (`sigma_mz`, noise floor, characteristic peak width `FWHM_0`) must be **estimated directly from each study's raw data**.

2. **Two Non-Negotiable Algorithmic Constraints in Phase 1 (`chromafm.extractor`)**:
   - **No Gaussian Peak Shape Assumption**: Peaks frequently exhibit severe HILIC tailing, fronting, overloading, or co-eluting shoulders. Peak shapes must be modeled non-parametrically (cohort 2D EIC segmentation + local Shift-Invariant NMF / MCR-ALS deconvolution).
   - **True Consensus Integration**: Never detect peaks independently per sample and rely on ad-hoc gap-filling. Align across the cohort into 2D `N × T` EIC tensors, infer shared consensus peak profiles `h_k(t)`, and integrate every sample with bounded local micro-shifts `delta_ik`.
   - **Visual Auditability**: Every extraction run must support fast visual EIC inspection (HTML diagnostics / MZmine-compatible outputs) so analytical chemists can verify peak boundaries directly.

3. **Benchmark Metrics That Actually Matter**:
   - Do not optimize raw feature count. Always evaluate Phase 1 on:
     - Pooled-QC dilution series linearity (`R^2` and slope accuracy across known dilutions),
     - Technical pooled-QC CV / RSD (without post-hoc batch correction),
     - Integration-boundary consistency across replicates,
     - Recovery of asymmetric / co-eluting standards,
     - Wall-clock speed and memory footprint against `MZmine 4`, `asari`, `MassCube`, and `qAlgorithms`.

4. **Foundation Model Guardrails in Phase 2 (`chromafm.model`)**:
   - **Strict Study-Level Splits**: Never split samples randomly across train/val/test; always hold out entire studies/cohorts.
   - **Prevent Study-ID Confounding**: Never train a global cross-study disease classifier across single-disease studies. Compute disease/phenotype losses **strictly within studies** (cases vs. controls in the same study/batch), and use adversarial study erasure + pooled-QC / multi-method twin invariance on sample embeddings.
   - **Use Paired DDA MS2 Only During Pretraining / Evaluation**: Inference must remain **MS1-only**, while pretraining leverages embedded DDA MS2 (e.g., frozen `DreaMS` embeddings) for chemical distillation and ground-truth cross-study feature alignment pairs.

## Build Order

1. **Phase 0 (`corpus`)**: Metadata harvesting & streaming study ingestion from Pan-ReDU, MetaboLights (ISA-Tab), Metabolomics Workbench (mwTab), MassIVE/GNPS, and NORMAN.
2. **Phase 1 (`extractor` + `benchmarks`)**: Automatic non-Gaussian consensus integrator + quantitative benchmark suite.
3. **Phase 2 (`model`)**: Dual-level continuous-token Set Transformer serving phenotype prediction, batch-invariant sample embeddings, and soft cross-study feature alignment.
