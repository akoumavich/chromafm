"""Interactive HTML EIC visual audit & MZmine-compatible feature export."""

from __future__ import annotations

from pathlib import Path
from chromafm.extractor.consensus import ConsensusResult


def export_html_audit(result: ConsensusResult, output_html: Path, max_features: int = 50) -> Path:
    """Render side-by-side consensus EIC overlays for visual auditing by chemists.

    Implemented in Phase 1 Milestone 2 using Plotly interactive subplots.
    """
    raise NotImplementedError("Visual EIC HTML audit will be implemented in Phase 1 Milestone 2.")
