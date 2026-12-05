"""Command-line interface for ChromaFM."""

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from chromafm import __version__
from chromafm.corpus.massive import harvest_massive_study, list_public_massive_metabolomics_datasets
from chromafm.corpus.metabolights import harvest_metabolights_study, list_public_metabolights_studies
from chromafm.corpus.metabolomics_workbench import (
    fetch_mw_ftp_archive_index,
    harvest_mw_study,
    list_public_mw_studies,
)
from chromafm.corpus.ms2_embed import run_corpus_ms2_pipeline
from chromafm.corpus.panredu import download_redu_dump, ingest_panredu_tsv
from chromafm.corpus.schema import RunMetadata, dataframe_to_runs, runs_to_dataframe, summarize_study_assays
from chromafm.corpus.worker import list_corpus_summaries, process_catalog_shard, s3_download_file, s3_upload_file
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
        typer.Argument(help="Directory containing centroided or profile mzML / mzML.gz files for a study."),
    ],
    output_dir: Annotated[
        Path,
        typer.Argument(help="Directory to write consensus features, EIC patches, metadata, and HTML audit."),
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
        typer.Option(help="Parallel worker processes for mzML loading and consensus extraction."),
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


@app.command("harvest-mtbls")
def harvest_mtbls(
    output_dir: Annotated[
        Path,
        typer.Argument(help="Local directory to write harvested runs.parquet and studies.parquet."),
    ],
    studies: Annotated[
        str | None,
        typer.Option(help="Comma-separated MetaboLights IDs (e.g. MTBLS404,MTBLS1129,MTBLS315). If omitted, queries EBI REST API."),
    ] = None,
    limit: Annotated[
        int,
        typer.Option(help="Max public MetaboLights studies to scan when --studies is omitted."),
    ] = 50,
    order: Annotated[
        str,
        typer.Option(help="Study sampling order when --studies is omitted: stratified, newest, or oldest."),
    ] = "stratified",
    merge_catalog: Annotated[
        str | None,
        typer.Option(help="Optional existing runs.parquet (local or s3://) to merge and deduplicate into the output catalog."),
    ] = None,
    s3_catalog_prefix: Annotated[
        str | None,
        typer.Option(help="Optional s3://.../catalog prefix to upload runs.parquet and studies.parquet."),
    ] = None,
    skip_size_probe: Annotated[
        bool,
        typer.Option(help="Skip HTTP HEAD file-size probing for faster metadata harvesting."),
    ] = False,
    workers: Annotated[
        int,
        typer.Option(help="Concurrent HTTP worker threads (keep-alive pooled) for harvesting ISA-Tab metadata."),
    ] = 4,
    skip_existing: Annotated[
        bool,
        typer.Option(help="Skip MTBLS study_ids that already have runs in --merge-catalog."),
    ] = False,
) -> None:
    """Harvest 4-layer ISA-Tab metadata + verified mzML/mzXML URLs from MetaboLights."""
    output_dir.mkdir(parents=True, exist_ok=True)
    existing_runs: list[RunMetadata] = []
    if merge_catalog:
        src = Path(merge_catalog)
        if merge_catalog.startswith("s3://"):
            src = s3_download_file(merge_catalog, output_dir / "_prev_runs.parquet")
        if src.exists():
            existing_runs = dataframe_to_runs(pd.read_parquet(src))
            console.print(f"[cyan]Loaded {len(existing_runs)} existing runs from {merge_catalog} for merge[/cyan]")

    if studies:
        study_ids = [s.strip() for s in studies.split(",") if s.strip()]
    else:
        console.print(f"[cyan]Fetching public MetaboLights study index (limit={limit}, order={order})...[/cyan]")
        study_ids = list_public_metabolights_studies(limit=limit, order=order)
        if skip_existing and existing_runs:
            have_mtbls = {r.study_id.upper() for r in existing_runs if r.study_id.upper().startswith("MTBLS")}
            before = len(study_ids)
            study_ids = [sid for sid in study_ids if sid.upper() not in have_mtbls]
            console.print(
                f"[cyan]--skip-existing: skipped {before - len(study_ids)} already-harvested MTBLS studies -> {len(study_ids)} to scan[/cyan]"
            )

    t0 = time.perf_counter()
    new_runs: list[RunMetadata] = []
    hits = 0
    if workers <= 1 or len(study_ids) <= 1:
        for idx, sid in enumerate(study_ids, start=1):
            cat = harvest_metabolights_study(sid, probe_file_size=not skip_size_probe)
            if cat.runs:
                hits += 1
                new_runs.extend(cat.runs)
                console.print(f"[{idx}/{len(study_ids)}] {sid}: {len(cat.runs)} LC-HRMS mzML runs (title={(cat.title or '-')[:70]})")
            elif idx % 15 == 0 or idx == len(study_ids):
                console.print(
                    f"  [dim]progress {idx}/{len(study_ids)} ({hits} LC-HRMS studies, {len(new_runs)} runs, {time.perf_counter() - t0:.0f}s)[/dim]"
                )
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(study_ids))) as pool:
            fut_to_sid = {
                pool.submit(harvest_metabolights_study, sid, probe_file_size=not skip_size_probe): sid
                for sid in study_ids
            }
            for idx, fut in enumerate(as_completed(fut_to_sid), start=1):
                sid = fut_to_sid[fut]
                cat = fut.result()
                if cat.runs:
                    hits += 1
                    new_runs.extend(cat.runs)
                    console.print(
                        f"[{idx}/{len(study_ids)}] {sid}: {len(cat.runs)} LC-HRMS mzML runs (title={(cat.title or '-')[:70]})"
                    )
                elif idx % 15 == 0 or idx == len(study_ids):
                    console.print(
                        f"  [dim]progress {idx}/{len(study_ids)} ({hits} LC-HRMS studies, {len(new_runs)} runs, {time.perf_counter() - t0:.0f}s)[/dim]"
                    )

    # Deduplicate merged runs by (repository, study_id, assay_id, filename), preferring newly harvested metadata.
    dedup: dict[tuple[str, str, str, str], RunMetadata] = {}
    for r in existing_runs:
        dedup[(r.repository, r.study_id, r.assay_id, r.filename.lower())] = r
    for r in new_runs:
        dedup[(r.repository, r.study_id, r.assay_id, r.filename.lower())] = r
    all_runs = list(dedup.values())

    runs_df = runs_to_dataframe(all_runs)
    studies_df = summarize_study_assays(all_runs)
    runs_path = output_dir / "runs.parquet"
    studies_path = output_dir / "studies.parquet"
    runs_df.to_parquet(runs_path, index=False)
    studies_df.to_parquet(studies_path, index=False)

    console.print(
        f"[bold green]Saved {len(runs_df)} runs across {len(studies_df)} study-assays to {output_dir} "
        f"({time.perf_counter() - t0:.1f}s)[/bold green]"
    )
    if s3_catalog_prefix:
        prefix = s3_catalog_prefix.rstrip("/")
        s3_upload_file(runs_path, f"{prefix}/runs.parquet")
        s3_upload_file(studies_path, f"{prefix}/studies.parquet")
        console.print(f"[bold cyan]Uploaded catalog to {prefix}/[/bold cyan]")


@app.command("harvest-mw")
def harvest_mw(
    output_dir: Annotated[
        Path,
        typer.Argument(help="Local directory to write harvested runs.parquet and studies.parquet."),
    ],
    studies: Annotated[
        str | None,
        typer.Option(help="Comma-separated Metabolomics Workbench IDs (e.g. ST001234,ST002345). If omitted, queries MW REST API."),
    ] = None,
    limit: Annotated[
        int,
        typer.Option(help="Max public LC-HRMS Metabolomics Workbench studies to scan when --studies is omitted."),
    ] = 60,
    order: Annotated[
        str,
        typer.Option(help="Study sampling order when --studies is omitted: stratified, newest, or oldest."),
    ] = "stratified",
    merge_catalog: Annotated[
        str | None,
        typer.Option(help="Optional existing runs.parquet (local or s3://) to merge and deduplicate into the output catalog."),
    ] = None,
    s3_catalog_prefix: Annotated[
        str | None,
        typer.Option(help="Optional s3://.../catalog prefix to upload runs.parquet and studies.parquet."),
    ] = None,
    skip_zip_probe: Annotated[
        bool,
        typer.Option(help="Skip HTTP HEAD probing on *_Rawfiles.zip archives."),
    ] = False,
    workers: Annotated[
        int,
        typer.Option(help="Concurrent HTTP worker threads for harvesting mwTab metadata."),
    ] = 4,
) -> None:
    """Harvest 4-layer mwTab metadata + raw-archive URLs from NIH Metabolomics Workbench."""
    output_dir.mkdir(parents=True, exist_ok=True)
    existing_runs: list[RunMetadata] = []
    if merge_catalog:
        src = Path(merge_catalog)
        if merge_catalog.startswith("s3://"):
            src = s3_download_file(merge_catalog, output_dir / "_prev_runs.parquet")
        if src.exists():
            existing_runs = dataframe_to_runs(pd.read_parquet(src))
            console.print(f"[cyan]Loaded {len(existing_runs)} existing runs from {merge_catalog} for merge[/cyan]")

    if studies:
        study_ids = [s.strip() for s in studies.split(",") if s.strip()]
    else:
        console.print(f"[cyan]Fetching Metabolomics Workbench LC-HRMS study index (limit={limit}, order={order})...[/cyan]")
        study_ids = list_public_mw_studies(limit=limit, order=order)

    t0 = time.perf_counter()
    ftp_idx: dict[str, str] | None = None
    if not skip_zip_probe:
        console.print("[cyan]Fetching single-shot Metabolomics Workbench FTP /Studies archive index...[/cyan]")
        ftp_idx = fetch_mw_ftp_archive_index()
        console.print(f"[cyan]Indexed {len(ftp_idx):,} public MW raw archives from FTP /Studies[/cyan]")
    new_runs: list[RunMetadata] = []
    hits = 0
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(study_ids) or 1))) as pool:
        fut_to_sid = {
            pool.submit(harvest_mw_study, sid, probe_raw_zip=not skip_zip_probe, ftp_archive_index=ftp_idx): sid
            for sid in study_ids
        }
        for idx, fut in enumerate(as_completed(fut_to_sid), start=1):
            sid = fut_to_sid[fut]
            cat = fut.result()
            if cat.runs:
                hits += 1
                new_runs.extend(cat.runs)
                has_zip = "zip" if any(r.download_url for r in cat.runs) else "meta-only"
                console.print(
                    f"[{idx}/{len(study_ids)}] {sid}: {len(cat.runs)} runs ({has_zip}, title={(cat.title or '-')[:64]})"
                )
            elif idx % 15 == 0 or idx == len(study_ids):
                console.print(
                    f"  [dim]progress {idx}/{len(study_ids)} ({hits} MW studies, {len(new_runs)} runs, {time.perf_counter() - t0:.0f}s)[/dim]"
                )

    dedup: dict[tuple[str, str, str, str], RunMetadata] = {}
    for r in existing_runs:
        dedup[(r.repository, r.study_id, r.assay_id, r.filename.lower())] = r
    for r in new_runs:
        dedup[(r.repository, r.study_id, r.assay_id, r.filename.lower())] = r
    all_runs = list(dedup.values())

    runs_df = runs_to_dataframe(all_runs)
    studies_df = summarize_study_assays(all_runs)
    runs_path = output_dir / "runs.parquet"
    studies_path = output_dir / "studies.parquet"
    runs_df.to_parquet(runs_path, index=False)
    studies_df.to_parquet(studies_path, index=False)

    console.print(
        f"[bold green]Saved {len(runs_df)} runs across {len(studies_df)} study-assays to {output_dir} "
        f"({time.perf_counter() - t0:.1f}s)[/bold green]"
    )
    if s3_catalog_prefix:
        prefix = s3_catalog_prefix.rstrip("/")
        s3_upload_file(runs_path, f"{prefix}/runs.parquet")
        s3_upload_file(studies_path, f"{prefix}/studies.parquet")
        console.print(f"[bold cyan]Uploaded catalog to {prefix}/[/bold cyan]")


@app.command("harvest-redu")
def harvest_redu(
    output_dir: Annotated[
        Path,
        typer.Argument(help="Local directory to write harvested runs.parquet and studies.parquet."),
    ],
    tsv_path: Annotated[
        Path | None,
        typer.Option(help="Optional local ReDU TSV path. If omitted, downloads https://redu.gnps2.org/dump."),
    ] = None,
    min_runs_per_study: Annotated[int, typer.Option(help="Minimum runs per single-method study-assay.")] = 5,
    massive_only: Annotated[
        bool,
        typer.Option(help="Keep only MassIVE/GNPS MSV* studies with direct HTTPS .mzML download URLs."),
    ] = True,
    merge_catalog: Annotated[
        str | None,
        typer.Option(help="Optional existing runs.parquet (local or s3://) to merge and deduplicate into the output catalog."),
    ] = None,
    s3_catalog_prefix: Annotated[
        str | None,
        typer.Option(help="Optional s3://.../catalog prefix to upload runs.parquet and studies.parquet."),
    ] = None,
) -> None:
    """Download & ingest the global ReDU/GNPS MassIVE LC-HRMS metadata dump (100k+ DDA-rich mzML runs)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    existing_runs: list[RunMetadata] = []
    if merge_catalog:
        src = Path(merge_catalog)
        if merge_catalog.startswith("s3://"):
            src = s3_download_file(merge_catalog, output_dir / "_prev_runs.parquet")
        if src.exists():
            existing_runs = dataframe_to_runs(pd.read_parquet(src))
            console.print(f"[cyan]Loaded {len(existing_runs)} existing runs from {merge_catalog} for merge[/cyan]")

    local_tsv = tsv_path if tsv_path is not None else (output_dir / "redu_all_sampleinformation.tsv")
    if tsv_path is None:
        console.print("[cyan]Downloading global ReDU metadata dump (https://redu.gnps2.org/dump)...[/cyan]")
        download_redu_dump(local_tsv)
        console.print(f"[green]Downloaded ReDU dump ({local_tsv.stat().st_size / (1024 * 1024):.1f} MB in {time.perf_counter() - t0:.1f}s)[/green]")

    new_runs = ingest_panredu_tsv(
        local_tsv,
        min_runs_per_study=min_runs_per_study,
        mzml_only=True,
        massive_only=massive_only,
    )
    console.print(f"[cyan]Filtered ReDU dump -> {len(new_runs):,} untargeted LC-HRMS .mzML/.mzXML runs[/cyan]")

    dedup: dict[tuple[str, str, str, str], RunMetadata] = {}
    for r in existing_runs:
        dedup[(r.repository, r.study_id, r.assay_id, r.filename.lower())] = r
    for r in new_runs:
        dedup[(r.repository, r.study_id, r.assay_id, r.filename.lower())] = r
    all_runs = list(dedup.values())

    runs_df = runs_to_dataframe(all_runs)
    studies_df = summarize_study_assays(all_runs)
    runs_path = output_dir / "runs.parquet"
    studies_path = output_dir / "studies.parquet"
    runs_df.to_parquet(runs_path, index=False)
    studies_df.to_parquet(studies_path, index=False)

    console.print(
        f"[bold green]Saved {len(runs_df):,} runs across {len(studies_df):,} study-assays to {output_dir} "
        f"({time.perf_counter() - t0:.1f}s)[/bold green]"
    )
    if s3_catalog_prefix:
        prefix = s3_catalog_prefix.rstrip("/")
        s3_upload_file(runs_path, f"{prefix}/runs.parquet")
        s3_upload_file(studies_path, f"{prefix}/studies.parquet")
        console.print(f"[bold cyan]Uploaded catalog to {prefix}/[/bold cyan]")


@app.command("backfill-mw-ftp")
def backfill_mw_ftp(
    catalog_path: Annotated[
        str,
        typer.Argument(help="Local path or s3:// URI to existing runs.parquet catalog."),
    ],
    output_dir: Annotated[
        Path,
        typer.Argument(help="Local directory to write updated runs.parquet and studies.parquet."),
    ],
    s3_catalog_prefix: Annotated[
        str | None,
        typer.Option(help="Optional s3://.../catalog prefix to upload updated runs.parquet and studies.parquet."),
    ] = None,
) -> None:
    """Fast 5-second backfill of non-standard MW raw archive URLs from anonymous FTP `/Studies`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    src = Path(catalog_path)
    if catalog_path.startswith("s3://"):
        src = s3_download_file(catalog_path, output_dir / "_prev_runs.parquet")
    df = pd.read_parquet(src)
    console.print(f"[cyan]Loaded {len(df):,} runs from {catalog_path}[/cyan]")

    ftp_idx = fetch_mw_ftp_archive_index()
    console.print(f"[cyan]Indexed {len(ftp_idx):,} public MW raw archives from FTP /Studies[/cyan]")
    if not ftp_idx:
        console.print("[red]Failed to list FTP /Studies; aborting without overwriting catalog.[/red]")
        raise typer.Exit(code=1)

    is_mw = df["repository"].astype(str) == "metabolomics_workbench"
    missing_url = df["download_url"].isna() | (df["download_url"].astype(str).str.len() == 0)
    mapped = df["study_id"].astype(str).str.upper().map(ftp_idx)
    fill_mask = is_mw & missing_url & mapped.notna()
    n_filled_runs = int(fill_mask.sum())
    n_filled_studies = int(df.loc[fill_mask, "study_id"].nunique()) if n_filled_runs > 0 else 0
    if n_filled_runs > 0:
        df.loc[fill_mask, "download_url"] = mapped[fill_mask]

    runs_path = output_dir / "runs.parquet"
    studies_path = output_dir / "studies.parquet"
    df.to_parquet(runs_path, index=False)
    studies_df = summarize_study_assays(dataframe_to_runs(df))
    studies_df.to_parquet(studies_path, index=False)

    dl_total = int((df["download_url"].notna() & (df["download_url"].astype(str).str.len() > 0)).sum())
    console.print(
        f"[bold green]Backfilled {n_filled_runs:,} MW runs across {n_filled_studies:,} newly unlocked studies "
        f"(total downloadable={dl_total:,}, {time.perf_counter() - t0:.1f}s)[/bold green]"
    )
    if s3_catalog_prefix:
        prefix = s3_catalog_prefix.rstrip("/")
        s3_upload_file(runs_path, f"{prefix}/runs.parquet")
        s3_upload_file(studies_path, f"{prefix}/studies.parquet")
        console.print(f"[bold cyan]Uploaded catalog to {prefix}/[/bold cyan]")


@app.command("harvest-massive")
def harvest_massive(
    output_dir: Annotated[
        Path,
        typer.Argument(help="Local directory to write harvested runs.parquet and studies.parquet."),
    ],
    limit: Annotated[
        int,
        typer.Option(help="Max new MassIVE/GNPS metabolomics MSV* studies (outside existing catalog) to scan."),
    ] = 1500,
    order: Annotated[
        str,
        typer.Option(help="Study scan order: newest, oldest, or stratified."),
    ] = "newest",
    min_runs_per_study: Annotated[int, typer.Option(help="Minimum open-format MS runs per assay.")] = 5,
    max_runs_per_study: Annotated[int, typer.Option(help="Cap runs indexed per massive study.")] = 600,
    merge_catalog: Annotated[
        str | None,
        typer.Option(help="Optional existing runs.parquet (local or s3://) to merge and skip already-cataloged MSV studies."),
    ] = None,
    s3_catalog_prefix: Annotated[
        str | None,
        typer.Option(help="Optional s3://.../catalog prefix to upload runs.parquet and studies.parquet."),
    ] = None,
    workers: Annotated[
        int,
        typer.Option(help="Concurrent FTPS indexing threads (recommended 4-8 to stay polite to massive-ftp.ucsd.edu)."),
    ] = 6,
) -> None:
    """Harvest public MassIVE / GNPS2 untargeted LC-HRMS metabolomics datasets beyond ReDU via FTPS."""
    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    existing_runs: list[RunMetadata] = []
    existing_msv: set[str] = set()
    if merge_catalog:
        src = Path(merge_catalog)
        if merge_catalog.startswith("s3://"):
            src = s3_download_file(merge_catalog, output_dir / "_prev_runs.parquet")
        if src.exists():
            existing_runs = dataframe_to_runs(pd.read_parquet(src))
            existing_msv = {r.study_id.upper() for r in existing_runs if r.study_id.upper().startswith("MSV")}
            console.print(
                f"[cyan]Loaded {len(existing_runs):,} existing runs ({len(existing_msv):,} MSV studies already cataloged)[/cyan]"
            )

    console.print(
        f"[cyan]Querying MassIVE public dataset index (limit={limit}, order={order}, excluding {len(existing_msv)} existing MSV)...[/cyan]"
    )
    candidates = list_public_massive_metabolomics_datasets(
        exclude_studies=existing_msv,
        limit=limit if limit > 0 else None,
        order=order,
    )
    console.print(f"[cyan]Found {len(candidates):,} candidate new MassIVE metabolomics datasets to FTPS-index[/cyan]")

    new_runs: list[RunMetadata] = []
    hits = 0
    if candidates:
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(candidates)))) as pool:
            fut_to_meta = {
                pool.submit(
                    harvest_massive_study,
                    meta,
                    min_runs_per_study=min_runs_per_study,
                    max_runs_per_study=max_runs_per_study,
                ): meta
                for meta in candidates
            }
            for idx, fut in enumerate(as_completed(fut_to_meta), start=1):
                meta = fut_to_meta[fut]
                sid = meta["study_id"]
                try:
                    cat = fut.result()
                except Exception:
                    continue
                if cat.runs:
                    hits += 1
                    new_runs.extend(cat.runs)
                    console.print(
                        f"[{idx}/{len(candidates)}] {sid}: {len(cat.runs)} open-MS runs "
                        f"({meta.get('analyzer', 'unknown')}, title={(cat.title or '-')[:60]})"
                    )
                elif idx % 25 == 0 or idx == len(candidates):
                    console.print(
                        f"  [dim]progress {idx}/{len(candidates)} ({hits} new MSV studies, {len(new_runs):,} runs, {time.perf_counter() - t0:.0f}s)[/dim]"
                    )

    dedup: dict[tuple[str, str, str, str], RunMetadata] = {}
    for r in existing_runs:
        dedup[(r.repository, r.study_id, r.assay_id, r.filename.lower())] = r
    for r in new_runs:
        dedup[(r.repository, r.study_id, r.assay_id, r.filename.lower())] = r
    all_runs = list(dedup.values())

    runs_df = runs_to_dataframe(all_runs)
    studies_df = summarize_study_assays(all_runs)
    runs_path = output_dir / "runs.parquet"
    studies_path = output_dir / "studies.parquet"
    runs_df.to_parquet(runs_path, index=False)
    studies_df.to_parquet(studies_path, index=False)

    console.print(
        f"[bold green]Saved {len(runs_df):,} runs across {len(studies_df):,} study-assays (+{len(new_runs):,} new MassIVE runs across {hits} studies in {time.perf_counter() - t0:.1f}s)[/bold green]"
    )
    if s3_catalog_prefix:
        prefix = s3_catalog_prefix.rstrip("/")
        s3_upload_file(runs_path, f"{prefix}/runs.parquet")
        s3_upload_file(studies_path, f"{prefix}/studies.parquet")
        console.print(f"[bold cyan]Uploaded catalog to {prefix}/[/bold cyan]")


@app.command("audit-corpus")
def audit_corpus(
    catalog_path: Annotated[
        str,
        typer.Argument(help="Local path or s3:// URI to harvested runs.parquet metadata catalog."),
    ],
) -> None:
    """Summarize Phase 0 corpus metadata (modalities, multi-method twins, QCs, phenotypes, sizes)."""
    if catalog_path.startswith("s3://"):
        tmp_p = Path("/tmp/chromafm_audit_runs.parquet")
        s3_download_file(catalog_path, tmp_p)
        df = pd.read_parquet(tmp_p)
    else:
        df = pd.read_parquet(catalog_path)

    runs = dataframe_to_runs(df)
    summary_df = summarize_study_assays(runs)

    tbl = Table(title="ChromaFM Phase 0 Corpus Metadata Audit")
    tbl.add_column("Metric", style="cyan")
    tbl.add_column("Value", style="bold")
    tbl.add_row("Total runs", str(len(runs)))
    tbl.add_row("Distinct studies", str(df["study_id"].nunique() if not df.empty else 0))
    tbl.add_row("Distinct single-method assays", str(len(summary_df)))
    tbl.add_row("Biological runs", str(int((df["role"] == "biological").sum()) if not df.empty else 0))
    tbl.add_row("Pooled QC runs", str(int((df["role"] == "pooled_qc").sum()) if not df.empty else 0))
    tbl.add_row("Dilution QC runs", str(int((df["role"] == "dilution_qc").sum()) if not df.empty else 0))
    tbl.add_row("Blank runs", str(int((df["role"] == "blank").sum()) if not df.empty else 0))
    tbl.add_row(
        "Multi-method twin runs",
        str(int(summary_df["n_multi_method_twins"].sum()) if not summary_df.empty else 0),
    )
    tbl.add_row(
        "Assays with phenotype/disease labels",
        str(int((summary_df["n_distinct_phenotypes"] >= 2).sum()) if not summary_df.empty else 0),
    )
    if not df.empty:
        tbl.add_row("Analyzers", str(df["mass_analyzer"].value_counts().to_dict()))
        tbl.add_row("Polarities", str(df["polarity"].value_counts().to_dict()))
        tbl.add_row("Chromatographies", str(df["chromatography"].value_counts().to_dict()))
    console.print(tbl)

    if not summary_df.empty:
        st_tbl = Table(title="Study-Assay Breakdown (top 20)")
        for col in ("unit_id", "n_runs", "n_pooled_qc", "n_blank", "n_multi_method_twins", "polarity", "chromatography", "median_file_size_mb"):
            st_tbl.add_column(col)
        for rec in summary_df.head(20).to_dict(orient="records"):
            sz = f"{rec['median_file_size_mb']:.1f}" if pd.notna(rec["median_file_size_mb"]) else "-"
            st_tbl.add_row(
                str(rec["unit_id"]),
                str(rec["n_runs"]),
                str(rec["n_pooled_qc"]),
                str(rec["n_blank"]),
                str(rec["n_multi_method_twins"]),
                str(rec["polarity"]),
                str(rec["chromatography"]),
                sz,
            )
        console.print(st_tbl)


@app.command("stream-corpus")
def stream_corpus(
    runs_catalog: Annotated[
        str,
        typer.Argument(help="Local path or s3:// URI to runs.parquet catalog."),
    ],
    s3_corpus_prefix: Annotated[
        str,
        typer.Option(help="Destination s3://.../corpus prefix for compact extracted study shards."),
    ] = "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/corpus",
    shard_index: Annotated[int, typer.Option(help="Zero-based shard index.")] = 0,
    num_shards: Annotated[int, typer.Option(help="Total parallel shards.")] = 1,
    max_units: Annotated[int | None, typer.Option(help="Optional cap on number of study-assays to process.")] = None,
    max_runs_per_unit: Annotated[int | None, typer.Option(help="Optional cap on runs per study-assay for pilot tests.")] = None,
    unit_filter: Annotated[str | None, typer.Option(help="Optional substring filter on unit_id (e.g. MTBLS749).")] = None,
    max_file_mb: Annotated[float, typer.Option(help="Skip studies whose median mzML exceeds this MB limit.")] = 150.0,
    skip_profile: Annotated[bool, typer.Option(help="Skip profile-mode studies instead of auto-centroiding.")] = False,
    workers: Annotated[int, typer.Option(help="CPU worker processes for Phase 1 extraction.")] = 4,
    download_workers: Annotated[int, typer.Option(help="Concurrent HTTP download threads.")] = 3,
    work_dir: Annotated[Path, typer.Option(help="Ephemeral scratch directory (cleaned after every study).")] = Path("/tmp/chromafm_corpus_work"),
) -> None:
    """Stream studies from catalog -> download -> Phase 1 -> S3 corpus -> delete raw mzMLs."""
    results = process_catalog_shard(
        runs_catalog,
        s3_corpus_prefix=s3_corpus_prefix,
        work_dir=work_dir,
        shard_index=shard_index,
        num_shards=num_shards,
        max_units=max_units,
        max_runs_per_unit=max_runs_per_unit,
        unit_filter=unit_filter,
        max_file_mb=max_file_mb,
        allow_profile=not skip_profile,
        workers=workers,
        download_workers=download_workers,
    )
    ok = sum(1 for r in results if r.get("status") == "ok")
    skipped = sum(1 for r in results if str(r.get("status", "")).startswith("skipped"))
    err = sum(1 for r in results if r.get("status") == "error")
    console.print(f"[bold green]Shard {shard_index}/{num_shards} finished: ok={ok}, skipped={skipped}, error={err}[/bold green]")


@app.command("corpus-status")
def corpus_status(
    corpus_location: Annotated[
        str,
        typer.Argument(help="Local corpus dir or s3://.../corpus prefix."),
    ] = "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/corpus",
) -> None:
    """Summarize all extracted Phase 1 study-assays currently stored in S3 or locally."""
    recs = list_corpus_summaries(corpus_location)
    if not recs:
        console.print(f"[yellow]No extracted study-assays found under {corpus_location}[/yellow]")
        return

    tot_runs = sum(int(r.get("n_samples", r.get("n_runs", 0))) for r in recs)
    tot_feats = sum(int(r.get("n_features", 0)) for r in recs)
    tot_groups = sum(int(r.get("n_groups", 0)) for r in recs)
    tot_ms2 = sum(int(r.get("n_paired_ms2", 0)) for r in recs)
    studies = {str(r.get("study_id", "")) for r in recs if r.get("study_id")}

    tbl = Table(title=f"ChromaFM Extracted Corpus ({len(recs)} assays / {len(studies)} studies)")
    for col in ("unit_id", "runs", "features", "groups", "hq_qc", "ms2", "qc_rsd_hq", "fwhm_s", "ppm", "wall_s"):
        tbl.add_column(col)

    for r in recs:
        qcm = r.get("qc_metrics") if isinstance(r.get("qc_metrics"), dict) else {}
        qc = qcm.get("pooled_qc_median_rsd_hq") or r.get("pooled_qc_median_rsd_hq")
        qc_str = f"{float(qc) * 100:.1f}%" if isinstance(qc, (int, float)) else "-"
        hq_n = qcm.get("pooled_qc_n_hq_present")
        hq_str = f"{int(hq_n):,}" if isinstance(hq_n, (int, float)) else "-"
        met = r.get("metrology") if isinstance(r.get("metrology"), dict) else {}
        tim = r.get("timings_sec") if isinstance(r.get("timings_sec"), dict) else {}
        fwhm = met.get("median_fwhm_sec")
        ppm = met.get("mass_error_ppm_median")
        wall = tim.get("wall_total") or tim.get("total")
        n_runs = int(r.get("n_samples", r.get("n_runs", 0)))
        tbl.add_row(
            str(r.get("unit_id", "-"))[:50],
            str(n_runs),
            f"{int(r.get('n_features', 0)):,}",
            f"{int(r.get('n_groups', 0)):,}",
            hq_str,
            f"{int(r.get('n_paired_ms2', 0)):,}",
            qc_str,
            f"{float(fwhm):.1f}" if isinstance(fwhm, (int, float)) else "-",
            f"{float(ppm):.2f}" if isinstance(ppm, (int, float)) else "-",
            f"{float(wall):.0f}" if isinstance(wall, (int, float)) else "-",
        )
    console.print(tbl)
    console.print(
        f"[bold cyan]Totals:[/bold cyan] {len(recs)} assays | {len(studies)} studies | "
        f"{tot_runs:,} runs | {tot_feats:,} features ({tot_groups:,} groups) | {tot_ms2:,} paired DDA MS2 spectra"
    )


@app.command("embed-ms2")
def embed_ms2(
    corpus_location: Annotated[
        str,
        typer.Argument(help="Local corpus dir or s3://.../corpus prefix."),
    ] = "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/corpus",
    backend: Annotated[
        str,
        typer.Option(help="Embedding backend: auto (DreaMS if installed else highres_proj), dreams, or highres_proj."),
    ] = "auto",
    batch_size: Annotated[int, typer.Option(help="GPU inference batch size for DreaMS.")] = 256,
    precursor_tol_ppm: Annotated[float, typer.Option(help="Precursor m/z tolerance (ppm) for cross-study alignment pairs.")] = 10.0,
    min_embed_cosine: Annotated[float, typer.Option(help="Minimum MS2 embedding cosine for positive alignment pairs.")] = 0.85,
    min_mod_cosine: Annotated[float, typer.Option(help="Minimum Modified Cosine verification score.")] = 0.60,
    overwrite: Annotated[bool, typer.Option(help="Re-embed assays that already have ms2_embeddings.parquet.")] = False,
) -> None:
    """Embed paired DDA MS2 spectra (DreaMS) and build cross-study feature alignment pairs."""
    summary = run_corpus_ms2_pipeline(
        corpus_location,
        backend=backend,
        batch_size=batch_size,
        skip_existing=not overwrite,
        precursor_tol_ppm=precursor_tol_ppm,
        min_embed_cosine=min_embed_cosine,
        min_mod_cosine=min_mod_cosine,
    )
    tbl = Table(title="ChromaFM MS2 Distillation & Cross-Study Alignment")
    tbl.add_column("Metric", style="bold")
    tbl.add_column("Value")
    for k, v in summary.items():
        tbl.add_row(str(k), str(v))
    console.print(tbl)


if __name__ == "__main__":
    app()
