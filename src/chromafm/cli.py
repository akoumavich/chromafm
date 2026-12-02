"""Command-line interface for ChromaFM."""

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from chromafm import __version__
from chromafm.extractor.pipeline import extract_directory

app = typer.Typer(
    name="chromafm",
    help="ChromaFM: From-scratch LC-MS1 consensus feature extraction and foundation model.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def version() -> None:
    """Print the ChromaFM version."""
    console.print(f"[bold cyan]chromafm[/bold cyan] v{__version__}")


@app.command()
def extract(
    input_dir: Annotated[
        Path,
        typer.Argument(help="Directory containing centroided mzML / mzML.gz files for a study."),
    ],
    output_dir: Annotated[
        Path,
        typer.Argument(help="Directory to write consensus features, EIC patches, and HTML audit."),
    ],
    study_id: Annotated[
        str | None,
        typer.Option(help="Optional study identifier (defaults to input directory name)."),
    ] = None,
    min_dqs: Annotated[
        float,
        typer.Option(help="Minimum Data Quality Score in [0, 1] to retain a consensus feature."),
    ] = 0.20,
    workers: Annotated[
        int,
        typer.Option(help="Parallel worker threads for mzML file loading."),
    ] = 4,
    audit_max_features: Annotated[
        int,
        typer.Option(help="Number of consensus EIC overlays to render in audit.html."),
    ] = 24,
    no_ms2: Annotated[
        bool,
        typer.Option(help="Skip scanning embedded DDA MS2 spectra."),
    ] = False,
) -> None:
    """Run Phase 1 automatic, parameter-free consensus extraction on a study."""
    console.print(f"[bold cyan]ChromaFM Phase 1[/bold cyan] extracting study from [green]{input_dir}[/green] ...")
    extraction, paths = extract_directory(
        input_dir=input_dir,
        output_dir=output_dir,
        study_id=study_id,
        min_dqs=min_dqs,
        max_workers=workers,
        audit_max_features=audit_max_features,
        load_ms2=not no_ms2,
    )

    met = extraction.metrology
    res = extraction.result
    tbl = Table(title=f"ChromaFM Extraction Summary — {res.study_id}")
    tbl.add_column("Metric", style="cyan")
    tbl.add_column("Value", style="bold")
    tbl.add_row("Runs", str(len(res.sample_ids)))
    tbl.add_row("Consensus features", str(len(res.features)))
    tbl.add_row("Deconvolved (MCR-ALS)", str(sum(1 for f in res.features if f.is_deconvolved)))
    tbl.add_row("Pseudospectrum groups", str(len(extraction.groups)))
    tbl.add_row("Paired DDA MS2", str(len(extraction.paired_ms2)))
    tbl.add_row(
        "σ_m/z (med / p95)",
        f"{met.mass_error_ppm_median:.2f} / {met.mass_error_ppm_p95:.2f} ppm (α={met.analyzer_scaling_exponent:.2f})",
    )
    tbl.add_row("Median FWHM₀", f"{met.median_fwhm_sec:.2f} s ({met.scan_rate_hz:.2f} Hz)")
    tbl.add_row("Noise floor (MAD)", f"{met.noise_floor_mad:.1f}")
    tbl.add_row("Wall time", f"{extraction.timings_sec.get('wall_total', extraction.timings_sec['total']):.2f} s")
    console.print(tbl)

    console.print("[bold]Outputs written:[/bold]")
    for k, p in paths.items():
        console.print(f"  - {k}: {p}")


@app.command()
def audit_corpus(
    catalog_path: Annotated[
        Path,
        typer.Argument(help="Path to harvested Pan-ReDU / ISA-Tab / mwTab metadata catalog."),
    ],
) -> None:
    """Summarize Phase 0 corpus metadata (modalities, multi-method twins, QCs, paired MS2)."""
    console.print(f"[yellow]Phase 0 corpus auditor scaffold ready.[/yellow] Catalog: {catalog_path}")
    raise typer.Exit(code=0)


if __name__ == "__main__":
    app()
