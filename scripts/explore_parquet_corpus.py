"""Read-only exploration & overlap audit of the 290k S3 Parquet LC-MS corpus vs ChromaFM's existing corpus.

Inspects:
  1. Exact file layout, schemas, and statistics of:
       - s3://.../qiaochu_folder/datasets-construction/corpus-v0.4.0_subset-v0.1.0/
       - s3://.../qiaochu_folder/datasets-construction/corpus-v0.4.0_subset-v0.2.0/
  2. Exact PyArrow schema, sample rows, MS levels, RT units, and sizes of sample raw `.parquet`
     run files across MSV / MTBLS / ST.
  3. Study-level & run-level disjointness between v0.1.0 and v0.2.0, and exact overlap/diff against
     ChromaFM's current extracted corpus (`s3://.../mohsen_folder/chromafm/corpus/`) to identify:
       - New studies in v0.1.0 + v0.2.0 to extract
       - Studies unique to ChromaFM's current corpus -> candidates for `corpus-v0.4.0_subset-v0.3.0/`
  4. Metadata coverage audit across manifest/stats columns (flagging studies missing metadata).
"""

from __future__ import annotations

import argparse
from collections import Counter
import io
import json
from pathlib import Path
import re
from typing import Any

import boto3
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


DEFAULT_SUBSETS = [
    "s3://sagemaker-eu-central-2-302263068870/qiaochu_folder/datasets-construction/corpus-v0.4.0_subset-v0.1.0/",
    "s3://sagemaker-eu-central-2-302263068870/qiaochu_folder/datasets-construction/corpus-v0.4.0_subset-v0.2.0/",
]
DEFAULT_CHROMAFM_CORPUS = "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/corpus/"


def _parse_s3(uri: str) -> tuple[str, str]:
    rest = uri.replace("s3://", "", 1)
    bucket, _, key = rest.partition("/")
    return bucket, key.strip("/")


def _list_keys(s3, bucket: str, prefix: str, *, max_keys: int | None = None) -> list[dict[str, Any]]:
    pfx = f"{prefix}/" if prefix and not prefix.endswith("/") else prefix
    paginator = s3.get_paginator("list_objects_v2")
    out: list[dict[str, Any]] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=pfx):
        for obj in page.get("Contents", []):
            out.append({"Key": str(obj["Key"]), "Size": int(obj["Size"])})
            if max_keys is not None and len(out) >= max_keys:
                return out
    return out


def _list_common_prefixes(s3, bucket: str, prefix: str) -> list[str]:
    pfx = f"{prefix}/" if prefix and not prefix.endswith("/") else prefix
    paginator = s3.get_paginator("list_objects_v2")
    out: list[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=pfx, Delimiter="/"):
        for cp in page.get("CommonPrefixes", []):
            p = str(cp["Prefix"]).rstrip("/")
            out.append(p.split("/")[-1])
    return sorted(out)


def _read_parquet_s3(s3, bucket: str, key: str) -> tuple[pq.ParquetFile, pd.DataFrame]:
    body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    buf = io.BytesIO(body)
    pf = pq.ParquetFile(buf)
    df = pf.read().to_pandas()
    return pf, df


def _infer_repo(study_id: str) -> str:
    s = str(study_id).upper()
    if s.startswith("MTBLS"):
        return "MTBLS"
    if s.startswith("MSV"):
        return "MSV"
    if s.startswith("ST"):
        return "ST"
    return "OTHER"


def _guess_study_col(df: pd.DataFrame) -> str | None:
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in ("study_id", "study", "dataset_id", "dataset", "accession", "study_accession", "project_id"):
        if cand in cols_lower:
            return cols_lower[cand]
    # Fallback: look for any column containing MTBLS / MSV / ST identifiers
    pat = re.compile(r"^(MTBLS\d+|MSV\d+|ST\d+)$", re.IGNORECASE)
    for col in df.columns:
        vals = df[col].dropna().astype(str).head(50)
        if len(vals) > 0 and sum(bool(pat.match(v.strip())) for v in vals) >= max(1, len(vals) // 3):
            return col
    return None


def _col_coverage_summary(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    n = max(1, len(df))
    out: dict[str, dict[str, Any]] = {}
    for col in df.columns:
        s = df[col]
        first_valid = None
        if len(s) > 0:
            nn = s.dropna()
            if len(nn) > 0:
                first_valid = nn.iloc[0]
        if isinstance(first_valid, (list, np.ndarray, dict)):
            n_valid = 0
            examples_list: list[str] = []
            for v in s:
                if v is None:
                    continue
                if isinstance(v, (list, np.ndarray, dict)) and len(v) > 0:
                    n_valid += 1
                    if len(examples_list) < 3:
                        examples_list.append(repr(v)[:100])
            out[str(col)] = {
                "dtype": f"nested({type(first_valid).__name__})",
                "non_empty": n_valid,
                "coverage_pct": round(100.0 * n_valid / n, 2),
                "n_unique": -1,
                "sample": examples_list,
            }
            continue
        if s.dtype == object or str(s.dtype).startswith("string"):
            clean = s.dropna().astype(str).str.strip()
            non_empty = clean[(clean != "") & (~clean.str.lower().isin({"na", "nan", "none", "null", "unknown", "n/a"}))]
            n_valid = int(len(non_empty))
            examples = non_empty.value_counts().head(4).to_dict()
            n_uniq = int(non_empty.nunique())
        else:
            non_null = s.dropna()
            n_valid = int(len(non_null))
            try:
                n_uniq = int(non_null.nunique())
            except TypeError:
                n_uniq = -1
            if pd.api.types.is_numeric_dtype(s) and n_valid > 0:
                examples = {
                    "min": float(non_null.min()),
                    "median": float(non_null.median()),
                    "max": float(non_null.max()),
                }
            else:
                examples = non_null.astype(str).value_counts().head(4).to_dict()
        out[str(col)] = {
            "dtype": str(s.dtype),
            "non_empty": n_valid,
            "coverage_pct": round(100.0 * n_valid / n, 2),
            "n_unique": n_uniq,
            "sample": examples,
        }
    return out


def _inspect_raw_parquet_sample(s3, bucket: str, key: str, size_bytes: int) -> dict[str, Any]:
    body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    buf = io.BytesIO(body)
    pf = pq.ParquetFile(buf)
    schema_fields = {f.name: str(f.type) for f in pf.schema_arrow}
    n_rows = int(pf.metadata.num_rows)
    n_rg = int(pf.metadata.num_row_groups)
    comp = pf.metadata.row_group(0).column(0).compression if n_rg > 0 and pf.metadata.num_columns > 0 else "unknown"
    df_head = pf.read_row_group(0).to_pandas() if n_rg > 0 else pd.DataFrame()
    col_stats: dict[str, Any] = {}
    for col in df_head.columns:
        s = df_head[col]
        if pd.api.types.is_numeric_dtype(s):
            nn = s.dropna()
            if len(nn) > 0:
                col_stats[col] = {
                    "min": float(nn.min()),
                    "p50": float(nn.median()),
                    "max": float(nn.max()),
                    "nunique_rg0": int(nn.nunique()),
                }
        else:
            first_val = s.dropna().iloc[0] if len(s.dropna()) > 0 else None
            if isinstance(first_val, (list, np.ndarray)):
                lens = [len(v) for v in s.dropna().head(200) if isinstance(v, (list, np.ndarray))]
                col_stats[col] = {
                    "nested_len_min": int(min(lens)) if lens else 0,
                    "nested_len_med": float(np.median(lens)) if lens else 0.0,
                    "nested_len_max": int(max(lens)) if lens else 0,
                    "elem_sample": repr(first_val[:4])[:120],
                }
            else:
                col_stats[col] = {"top_vals_rg0": s.astype(str).value_counts().head(5).to_dict()}

    preview_rows: list[dict[str, Any]] = []
    for rec in df_head.head(3).to_dict(orient="records"):
        clean_rec: dict[str, Any] = {}
        for k, v in rec.items():
            if isinstance(v, (list, np.ndarray)):
                arr = list(v[:4])
                clean_rec[k] = f"len={len(v)} head={arr}"
            elif isinstance(v, (np.floating, float)):
                clean_rec[k] = round(float(v), 5)
            elif isinstance(v, (np.integer, int)):
                clean_rec[k] = int(v)
            else:
                clean_rec[k] = str(v)[:80]
        preview_rows.append(clean_rec)

    return {
        "key": key,
        "size_mb": round(size_bytes / (1024 * 1024), 3),
        "num_rows": n_rows,
        "num_row_groups": n_rg,
        "compression": str(comp),
        "schema": schema_fields,
        "rg0_col_stats": col_stats,
        "preview_rows": preview_rows,
    }


def _inspect_subset(s3, uri: str) -> dict[str, Any]:
    bucket, prefix = _parse_s3(uri)
    name = prefix.split("/")[-1]
    print(f"\n{'=' * 76}\nSUBSET: {name} ({uri})\n{'=' * 76}", flush=True)

    manifest_objs = _list_keys(s3, bucket, f"{prefix}/manifest")
    stats_objs = _list_keys(s3, bucket, f"{prefix}/stats")
    print(f"manifest/ files: {[o['Key'].split('/')[-1] for o in manifest_objs]}", flush=True)
    print(f"stats/ files:    {[o['Key'].split('/')[-1] for o in stats_objs]}", flush=True)

    # Read manifest parquet(s)
    manifest_info: dict[str, Any] = {}
    manifest_df: pd.DataFrame | None = None
    for obj in manifest_objs:
        if obj["Key"].endswith(".parquet"):
            pf, df = _read_parquet_s3(s3, bucket, obj["Key"])
            fname = obj["Key"].split("/")[-1]
            manifest_info[fname] = {
                "size_mb": round(obj["Size"] / (1024 * 1024), 3),
                "rows": int(len(df)),
                "columns": _col_coverage_summary(df),
            }
            if manifest_df is None or len(df) > len(manifest_df):
                manifest_df = df

    # Read stats/subset_stats.parquet, stats/file_stats.parquet, and stats/file_stats_with_sample_role.parquet
    stats_info: dict[str, Any] = {}
    file_stats_df: pd.DataFrame | None = None
    for obj in stats_objs:
        fname = obj["Key"].split("/")[-1]
        if fname in {"subset_stats.parquet", "file_stats.parquet", "file_stats_with_sample_role.parquet"}:
            _, df = _read_parquet_s3(s3, bucket, obj["Key"])
            stats_info[fname] = {
                "size_mb": round(obj["Size"] / (1024 * 1024), 3),
                "rows": int(len(df)),
                "columns": _col_coverage_summary(df),
            }
            if fname == "subset_stats.parquet":
                stats_info[fname]["records"] = df.head(10).to_dict(orient="records")
            if fname == "file_stats.parquet":
                file_stats_df = df

    # List study folders directly under parquet/{MSV,MTBLS,ST}/
    repo_dirs = _list_common_prefixes(s3, bucket, f"{prefix}/parquet")
    studies_by_repo: dict[str, list[str]] = {}
    sample_parquets: dict[str, dict[str, Any]] = {}
    for repo in repo_dirs:
        sids = _list_common_prefixes(s3, bucket, f"{prefix}/parquet/{repo}")
        studies_by_repo[repo] = sids
        # Grab 1 sample raw parquet file from the first study in this repo
        if sids:
            cand_objs = _list_keys(s3, bucket, f"{prefix}/parquet/{repo}/{sids[0]}", max_keys=10)
            pq_objs = [o for o in cand_objs if o["Key"].endswith(".parquet") and o["Size"] > 0]
            if pq_objs:
                sample_parquets[repo] = _inspect_raw_parquet_sample(s3, bucket, pq_objs[0]["Key"], pq_objs[0]["Size"])

    all_parquet_studies = sorted({s for sids in studies_by_repo.values() for s in sids})
    manifest_studies: set[str] = set()
    study_col = None
    if manifest_df is not None:
        study_col = _guess_study_col(manifest_df)
        if study_col is not None:
            manifest_studies = set(manifest_df[study_col].dropna().astype(str).str.strip().unique())

    # Identify file-level metadata coverage per study if manifest_df has study_col
    missing_meta_studies: dict[str, list[str]] = {}
    if manifest_df is not None and study_col is not None:
        meta_cols = [
            c
            for c in manifest_df.columns
            if any(
                tok in c.lower()
                for tok in (
                    "polar",
                    "chrom",
                    "instr",
                    "analyz",
                    "matrix",
                    "tissue",
                    "organism",
                    "species",
                    "disease",
                    "pheno",
                    "group",
                    "sample_type",
                    "meta",
                    "isa",
                    "mwtab",
                    "redu",
                )
            )
        ]
        for mc in meta_cols:
            nn = manifest_df[mc].dropna()
            if len(nn) > 0 and isinstance(nn.iloc[0], (list, np.ndarray, dict)):
                valid = manifest_df[mc].apply(lambda v: isinstance(v, (list, np.ndarray, dict)) and len(v) > 0)
            else:
                s_val = manifest_df[mc].fillna("").astype(str).str.strip()
                valid = (s_val != "") & (~s_val.str.lower().isin({"na", "nan", "none", "null", "unknown", "n/a"}))
            by_study = valid.groupby(manifest_df[study_col].astype(str).str.strip()).any()
            missing_meta_studies[mc] = sorted(by_study[~by_study].index.tolist())

    print(f"parquet/ repos: { {r: len(v) for r, v in studies_by_repo.items()} } (total={len(all_parquet_studies)} studies)")
    if manifest_df is not None:
        print(f"manifest rows={len(manifest_df)} | study_col={study_col!r} | unique studies={len(manifest_studies)}")
        print("manifest columns & coverage:")
        for c, info in list(manifest_info.values())[0]["columns"].items():
            print(f"  - {c:30s} ({info['dtype']:12s}) cov={info['coverage_pct']:6.2f}% uniq={info['n_unique']:7d} sample={info['sample']}")
    if "subset_stats.parquet" in stats_info:
        print("subset_stats.parquet:", json.dumps(stats_info["subset_stats.parquet"]["records"], default=str))
    if file_stats_df is not None:
        print(f"file_stats.parquet rows={len(file_stats_df)} | cols={list(file_stats_df.columns)}")
        for c, info in stats_info["file_stats.parquet"]["columns"].items():
            print(f"  - {c:30s} ({info['dtype']:12s}) cov={info['coverage_pct']:6.2f}% sample={info['sample']}")
    if "file_stats_with_sample_role.parquet" in stats_info:
        sr = stats_info["file_stats_with_sample_role.parquet"]
        extra_cols = [c for c in sr["columns"] if file_stats_df is None or c not in file_stats_df.columns]
        print(f"file_stats_with_sample_role.parquet rows={sr['rows']} | extra_cols={extra_cols}")
        for c in extra_cols:
            info = sr["columns"][c]
            print(f"  - {c:30s} ({info['dtype']:12s}) cov={info['coverage_pct']:6.2f}% sample={info['sample']}")
    for repo, sp in sample_parquets.items():
        print(f"\nSample raw parquet [{repo}]: {sp['key']} ({sp['size_mb']} MB, {sp['num_rows']:,} rows, {sp['num_row_groups']} RGs, {sp['compression']})")
        print(f"  schema: {sp['schema']}")
        print(f"  rg0_stats: {sp['rg0_col_stats']}")
        print(f"  preview[0]: {sp['preview_rows'][0] if sp['preview_rows'] else None}")

    return {
        "name": name,
        "uri": uri,
        "manifest_files": [o["Key"].split("/")[-1] for o in manifest_objs],
        "stats_files": [o["Key"].split("/")[-1] for o in stats_objs],
        "manifest_info": manifest_info,
        "stats_info": stats_info,
        "studies_by_repo": {r: len(v) for r, v in studies_by_repo.items()},
        "parquet_studies": all_parquet_studies,
        "manifest_studies": sorted(manifest_studies),
        "manifest_study_col": study_col,
        "sample_parquets": sample_parquets,
        "missing_meta_counts": {k: len(v) for k, v in missing_meta_studies.items()},
        "missing_meta_studies": missing_meta_studies,
    }


def _inspect_chromafm_corpus(s3, uri: str) -> dict[str, Any]:
    bucket, prefix = _parse_s3(uri)
    unit_names = _list_common_prefixes(s3, bucket, prefix)
    studies: dict[str, list[str]] = {}
    for u in unit_names:
        if u.startswith("_"):
            continue
        sid = u.split("__", 1)[0]
        studies.setdefault(sid, []).append(u)
    repo_counts = Counter(_infer_repo(s) for s in studies)
    print(f"\n{'=' * 76}\nEXISTING CHROMAFM CORPUS ({uri})\n{'=' * 76}")
    print(f"Total unit folders: {len(unit_names)} | Unique studies: {len(studies)} | By repo: {dict(repo_counts)}")
    return {
        "uri": uri,
        "n_units": len(unit_names),
        "n_studies": len(studies),
        "by_repo": dict(repo_counts),
        "studies": sorted(studies.keys()),
        "units_per_study": {k: len(v) for k, v in studies.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Explore 290k S3 Parquet corpus subsets and overlap with ChromaFM.")
    parser.add_argument("--subsets", nargs="+", default=DEFAULT_SUBSETS)
    parser.add_argument("--chromafm-corpus", default=DEFAULT_CHROMAFM_CORPUS)
    parser.add_argument("--output-json", default="/tmp/parquet_corpus_audit.json")
    args = parser.parse_args()

    s3 = boto3.client("s3")
    subset_reports = [_inspect_subset(s3, u) for u in args.subsets]
    chroma_report = _inspect_chromafm_corpus(s3, args.chromafm_corpus)

    s1 = set(subset_reports[0]["parquet_studies"]) if len(subset_reports) > 0 else set()
    s2 = set(subset_reports[1]["parquet_studies"]) if len(subset_reports) > 1 else set()
    s_union = s1 | s2
    s_inter = s1 & s2
    s_chroma = set(chroma_report["studies"])

    overlap_with_chroma = sorted(s_union & s_chroma)
    new_to_extract = sorted(s_union - s_chroma)
    chroma_only_v03 = sorted(s_chroma - s_union)

    def _repo_breakdown(sids: list[str]) -> dict[str, int]:
        return dict(Counter(_infer_repo(s) for s in sids))

    overlap_summary = {
        "v0.1.0_studies": len(s1),
        "v0.2.0_studies": len(s2),
        "v0.1.0_and_v0.2.0_overlap": len(s_inter),
        "v0.1.0_union_v0.2.0_studies": len(s_union),
        "v0.1.0_union_v0.2.0_by_repo": _repo_breakdown(sorted(s_union)),
        "chromafm_existing_studies": len(s_chroma),
        "overlap_union_and_chromafm": len(overlap_with_chroma),
        "overlap_by_repo": _repo_breakdown(overlap_with_chroma),
        "new_studies_in_290k_to_extract": len(new_to_extract),
        "new_studies_by_repo": _repo_breakdown(new_to_extract),
        "chromafm_only_for_subset_v0.3.0": len(chroma_only_v03),
        "subset_v0.3.0_by_repo": _repo_breakdown(chroma_only_v03),
        "subset_v0.3.0_study_ids": chroma_only_v03,
    }

    print(f"\n{'=' * 76}\nOVERLAP & DISJOINT SUBSET PLAN SUMMARY\n{'=' * 76}")
    print(json.dumps({k: v for k, v in overlap_summary.items() if k != "subset_v0.3.0_study_ids"}, indent=2))
    print(f"Sample v0.3.0 candidate studies (first 25): {chroma_only_v03[:25]}")

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    full_report = {
        "subsets": subset_reports,
        "chromafm_corpus": chroma_report,
        "overlap_summary": overlap_summary,
    }
    out_path.write_text(json.dumps(full_report, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved full audit JSON -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
