# Data

## Source
Public U.S. vehicle safety recall data from NHTSA (National Highway Traffic Safety Administration).

* Datasets page: https://www.nhtsa.gov/nhtsa-datasets-and-apis
* File used: `FLAT_RCL_POST_2010.zip` (recalls received since 2010, ~15 MB zipped, ~300 MB unzipped, tab-delimited)
* Field spec: https://static.nhtsa.gov/odi/ffdd/rcl/RCL.txt

NHTSA refreshes the file daily.

## Folders
| Folder | Committed? | What |
|---|---|---|
| `raw/` | No (git-ignored) | The downloaded zip. Get it with `python scripts/download_data.py`. |
| `snapshot/` | **Yes** | `recalls_2018_2024.jsonl.gz`, the filtered subset, one JSON record per recall campaign (~200 KB). |

## Why a committed snapshot?
Eval scores are only comparable if the corpus stays the same. Since the raw file changes daily, the
pipeline is split in two:

1. `python -m src.ingest snapshot` rebuilds the snapshot from `raw/`. Run it on purpose, then
   re-run the evals and update the baseline in the same commit.
2. `python -m src.ingest build` embeds the snapshot and writes the FAISS index to `artifacts/`.
   CI and Docker only ever run this step.

## Subset definition (see `src/config.py`)
* Record type `V` (vehicles; excludes tires, equipment and child seats)
* Makes: Chevrolet, GMC, Buick, Cadillac, Ford, Toyota, Honda, Tesla
* Model years 2018–2024 (a recall is kept if any affected vehicle is in range)
* Rows are merged per campaign number: one record lists every affected make/model/year and component.

Known quirks:
* NHTSA lists some motorcycles under these makes (e.g. Honda), so they appear too.
* Summaries sometimes mention vehicles outside the subset (e.g. Lincoln in a Ford recall). The structured
  `vehicles` field only lists the in-subset ones.
* A recall reported in 2026 can still be in scope if it covers 2018–2024 model years.
