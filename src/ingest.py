"""Ingestion: NHTSA flat file -> clean records -> text documents -> embeddings -> FAISS.

Two stages, so the expensive/volatile part is separated from the reproducible one:

1. `snapshot`  Read the raw NHTSA zip (re-downloaded whenever you like), keep the
               subset we care about, merge rows into one record per recall
               campaign and write a small gzipped JSONL file that IS committed.
               Pinning the corpus keeps eval scores comparable between runs.
2. `build`     Read the snapshot, turn each record into one text document,
               embed it with a Hugging Face model and save a FAISS index.

Usage:
    python -m src.ingest snapshot     # needs data/raw/FLAT_RCL_POST_2010.zip
    python -m src.ingest build        # needs only the committed snapshot
    EMBEDDING_MODEL=BAAI/bge-small-en-v1.5 python -m src.ingest build
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import time
import zipfile
from collections import defaultdict
from pathlib import Path

from .config import Settings, get_settings

# Column order of the tab-delimited NHTSA recall file (see data/README.md,
# official spec: https://static.nhtsa.gov/odi/ffdd/rcl/RCL.txt).
COLUMNS = [
    "RECORD_ID", "CAMPNO", "MAKETXT", "MODELTXT", "YEARTXT", "MFGCAMPNO", "COMPNAME",
    "MFGNAME", "BGMAN", "ENDMAN", "RCLTYPECD", "POTAFF", "ODATE", "INFLUENCED_BY",
    "MFGTXT", "RCDATE", "DATEA", "RPNO", "FMVSS", "DESC_DEFECT", "CONEQUENCE_DEFECT",
    "CORRECTIVE_ACTION", "NOTES", "RCL_CMPT_ID", "MFR_COMP_NAME", "MFR_COMP_DESC",
    "MFR_COMP_PTNO", "DO_NOT_DRIVE", "PARK_OUTSIDE",
]


# ---------------------------------------------------------------------------
# Stage 1: raw flat file -> snapshot
# ---------------------------------------------------------------------------

def iter_raw_rows(zip_path: Path):
    """Yield one dict per line of the NHTSA flat file inside the zip."""
    with zipfile.ZipFile(zip_path) as zf:
        name = next(n for n in zf.namelist() if n.lower().endswith(".txt"))
        with zf.open(name) as fh:
            for line in io.TextIOWrapper(fh, encoding="latin-1", newline=""):
                fields = line.rstrip("\r\n").split("\t")
                if len(fields) != len(COLUMNS):
                    continue  # malformed line; the file is clean today but be defensive
                yield dict(zip(COLUMNS, fields, strict=True))


def _clean(text: str) -> str:
    return " ".join(text.split())  # collapse whitespace / stray line breaks


def _date(yyyymmdd: str) -> str | None:
    s = yyyymmdd.strip()
    return f"{s[:4]}-{s[4:6]}-{s[6:8]}" if len(s) == 8 and s.isdigit() else None


def build_snapshot(settings: Settings) -> list[dict]:
    """Filter the raw file and merge rows into one record per recall campaign.

    The raw file has one row per (campaign, make, model, year, component), so a
    single recall can span dozens of rows. For retrieval we want one document
    per recall, with the affected vehicles kept as structured metadata.
    """
    makes = set(settings.makes)
    campaigns: dict[str, dict] = {}
    vehicles: dict[str, dict[tuple[str, str], set[int]]] = defaultdict(lambda: defaultdict(set))
    components: dict[str, set[str]] = defaultdict(set)

    for row in iter_raw_rows(settings.raw_zip):
        if row["RCLTYPECD"] != "V" or row["MAKETXT"] not in makes:
            continue  # vehicles only (not tires/equipment/child seats), selected makes
        if not row["YEARTXT"].isdigit():
            continue
        year = int(row["YEARTXT"])
        if not settings.year_min <= year <= settings.year_max:
            continue

        cid = row["CAMPNO"].strip()
        vehicles[cid][(row["MAKETXT"].strip(), row["MODELTXT"].strip())].add(year)
        components[cid].add(row["COMPNAME"].strip())
        if cid not in campaigns:
            campaigns[cid] = {
                "campaign_id": cid,
                "manufacturer": _clean(row["MFGNAME"]),
                "report_date": _date(row["RCDATE"]),
                "potentially_affected": int(row["POTAFF"]) if row["POTAFF"].isdigit() else None,
                "summary": _clean(row["DESC_DEFECT"]),
                "consequence": _clean(row["CONEQUENCE_DEFECT"]),
                "remedy": _clean(row["CORRECTIVE_ACTION"]),
                "do_not_drive": row["DO_NOT_DRIVE"].strip().upper() == "YES",
                "park_outside": row["PARK_OUTSIDE"].strip().upper() == "YES",
            }

    records = []
    for cid, rec in campaigns.items():
        rec["vehicles"] = [
            {"make": make, "model": model, "years": sorted(years)}
            for (make, model), years in sorted(vehicles[cid].items())
        ]
        rec["makes"] = sorted({v["make"] for v in rec["vehicles"]})
        rec["model_years"] = sorted({y for v in rec["vehicles"] for y in v["years"]})
        rec["components"] = sorted(components[cid])
        records.append(rec)
    records.sort(key=lambda r: r["campaign_id"])
    return records


def write_snapshot(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # mtime=0 keeps the gzip bytes identical for identical content (clean git diffs)
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        for rec in records:
            gz.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))


def load_snapshot(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


# ---------------------------------------------------------------------------
# Stage 2: snapshot -> documents -> embeddings -> FAISS index
# ---------------------------------------------------------------------------

def _year_span(years: list[int]) -> str:
    return str(years[0]) if len(years) == 1 else f"{years[0]}-{years[-1]}"


_KEEP_UPPER = {"GMC", "EV", "HD", "SD", "XL", "XLT", "SUV", "RAV4"}


def _pretty(name: str) -> str:
    """'GMC SIERRA 2500HD' -> 'GMC Sierra 2500HD' (title case, but keep codes upper)."""
    return " ".join(w if w in _KEEP_UPPER or any(c.isdigit() for c in w) else w.title() for w in name.split())


def vehicles_text(rec: dict) -> str:
    return "; ".join(f"{_pretty(v['make'])} {_pretty(v['model'])} ({_year_span(v['years'])})" for v in rec["vehicles"])


def record_to_document(rec: dict) -> str:
    """The text that gets embedded. Order matters: models truncate long inputs
    (MiniLM at 256 tokens), so the most discriminative fields go first."""
    return (
        f"Recall {rec['campaign_id']}. "
        f"Vehicles: {vehicles_text(rec)}. "
        f"Component: {', '.join(rec['components'])}. "
        f"Defect: {rec['summary']} "
        f"Consequence: {rec['consequence']} "
        f"Remedy: {rec['remedy']}"
    )


def build_index(settings: Settings) -> Path:
    import faiss  # heavy imports kept local so `snapshot` stays lightweight
    import numpy as np

    from .embeddings import embed_documents

    records = load_snapshot(settings.snapshot)
    docs = [record_to_document(r) for r in records]

    t0 = time.time()
    vectors = embed_documents(settings.embedding_model, docs)
    # Exact inner-product search. With ~1k docs brute force is instant; at
    # millions of vectors you would switch to an approximate index (IVF/HNSW).
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors))

    out = settings.index_dir
    out.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out / "faiss.index"))
    with open(out / "records.jsonl", "w", encoding="utf-8") as fh:
        for rec in records:  # row i of the index <-> line i of this file
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    manifest = {
        "embedding_model": settings.embedding_model,
        "dim": int(vectors.shape[1]),
        "n_docs": len(records),
        "snapshot_sha256": hashlib.sha256(settings.snapshot.read_bytes()).hexdigest(),
        "embed_seconds": round(time.time() - t0, 1),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Indexed {len(records)} recalls with {settings.embedding_model} -> {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["snapshot", "build", "all"], nargs="?", default="build")
    parser.add_argument("--embedding-model", help="override EMBEDDING_MODEL")
    args = parser.parse_args()

    overrides = {"embedding_model": args.embedding_model} if args.embedding_model else {}
    settings = get_settings(**overrides)

    if args.stage in ("snapshot", "all"):
        if not settings.raw_zip.exists():
            raise SystemExit(f"Missing {settings.raw_zip}. Run: python scripts/download_data.py")
        records = build_snapshot(settings)
        write_snapshot(records, settings.snapshot)
        print(f"Wrote {len(records)} recall records -> {settings.snapshot}")
    if args.stage in ("build", "all"):
        build_index(settings)


if __name__ == "__main__":
    main()
