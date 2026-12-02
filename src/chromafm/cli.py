"""Command-line interface for ChromaFM."""

from pathlib import Path
import typer
from rich.console import Console

from chromafm import __version__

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
    input_dir: Path = typer.Argument(..., help="Directory containing centroided mzML files for a study."),
    output_dir: Path = typer.Argument(..., help="Directory to write consensus features, EIC patches, and HTML audit."),
) -> None:
    """Run Phase 1 automatic, parameter-free consensus extraction on a study."""
    console.print(
        f"[yellow]Phase 1 extractor scaffold ready.[/yellow] "
        f"Input: {input_dir} -> Output: {output_dir}"
    )
    raise typer.Exit(code=0)


@app.command()
def audit_corpus(
    catalog_path: Path = typer.Argument(..., help="Path to harvested Pan-ReDU / ISA-Tab / mwTab metadata catalog."),
) -> None:
    """Summarize Phase 0 corpus metadata (modalities, multi-method twins, QCs, paired MS2)."""
    console.print(f"[yellow]Phase 0 corpus auditor scaffold ready.[/yellow] Catalog: {catalog_path}")
    raise typer.Exit(code=0)


if __name__ == "__main__":
    app()
