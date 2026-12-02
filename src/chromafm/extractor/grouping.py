"""Isotope/adduct degeneracy grouping (khipu-style) & paired DDA MS2 extraction hook."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PseudospectrumGroup:
    """Group of co-eluting MS1 features originating from the same neutral molecule."""

    group_id: str
    estimated_neutral_mass: float | None
    apex_rt_sec: float
    member_feature_ids: list[str] = field(default_factory=list)
    isotope_ratios: dict[str, float] = field(default_factory=dict)  # e.g., {"M+1/M": 0.14}
    inferred_adducts: dict[str, str] = field(default_factory=dict)  # feature_id -> "[M+H]+"
