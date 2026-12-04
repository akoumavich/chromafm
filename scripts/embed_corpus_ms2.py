"""L4 GPU / CPU batch script to embed paired DDA MS2 spectra (DreaMS) and build cross-study alignment pairs."""

from __future__ import annotations

import argparse
import json

from chromafm.corpus.ms2_embed import dreams_available, run_corpus_ms2_pipeline

DEFAULT_CORPUS = "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/corpus"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Embed corpus/*/paired_ms2.parquet with frozen DreaMS (or high-res projection) and build cross-study alignment pairs."
    )
    parser.add_argument("--corpus", default=DEFAULT_CORPUS, help="Local corpus dir or s3://.../corpus prefix.")
    parser.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "dreams", "highres_proj"],
        help="MS2 embedding backend: auto (uses DreaMS if installed, else highres_proj), dreams, or highres_proj.",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--max-spectra-per-unit",
        type=int,
        default=3000,
        help="Cap spectra embedded per study-assay (ranked by feature DQS * log-area; 0 = all).",
    )
    parser.add_argument("--precursor-tol-ppm", type=float, default=10.0)
    parser.add_argument("--min-embed-cosine", type=float, default=0.85)
    parser.add_argument("--min-mod-cosine", type=float, default=0.60)
    parser.add_argument("--no-mod-cosine-verify", action="store_true", help="Skip Modified Cosine physical verification.")
    parser.add_argument("--overwrite", action="store_true", help="Re-embed units that already have ms2_embeddings.parquet.")
    parser.add_argument("--work-dir", default="/tmp/chromafm_ms2_embed")
    args = parser.parse_args()

    print(f"Corpus: {args.corpus} | requested backend={args.backend} | dreams_installed={dreams_available()}", flush=True)
    summary = run_corpus_ms2_pipeline(
        args.corpus,
        backend=args.backend,
        batch_size=args.batch_size,
        max_spectra_per_unit=args.max_spectra_per_unit,
        skip_existing=not args.overwrite,
        precursor_tol_ppm=args.precursor_tol_ppm,
        min_embed_cosine=args.min_embed_cosine,
        min_mod_cosine=args.min_mod_cosine,
        verify_mod_cosine=not args.no_mod_cosine_verify,
        work_dir=args.work_dir,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
