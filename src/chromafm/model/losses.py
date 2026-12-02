"""Multi-objective pretraining losses for ChromaFM Phase 2.

Planned loss suite (see docs/02_architecture_and_roadmap.md):
  - L1: Masked Abundance & Masked Mass/RT Modeling
  - L2: Paired DDA MS2 Distillation (frozen DreaMS targets)
  - L3: Cross-Study Feature Contrastive Loss (MS2 & NIST SRM 1950 anchors)
  - L4: Same-Sample Multi-Method Twin CLIP (RP-Pos <-> RP-Neg <-> HILIC)
  - L5: Pooled-QC Invariance + Gradient-Reversal Adversarial Study Erasure
  - L6: Strictly Within-Study Phenotype Contrast + Global Tissue/Species Heads
"""
