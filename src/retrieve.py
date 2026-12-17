"""Retrieval: question -> (optional metadata filters) -> top-k recall records.

Two ideas worth being able to explain in an interview:

* Hybrid of semantic + structured search. Embeddings are good at "brake fluid
  leak" ~ "loss of braking", but bad at exact facts like "2021" or "GMC". So we
  pull make / year constraints out of the question (or take them from the API
  call) and apply them as hard metadata filters, then rank by cosine similarity.
* Filter-then-rank. The corpus is ~1k docs, so we score everything and filter in
  Python. At larger scale you'd push filters into the vector store (FAISS
  IDSelector, Chroma `where=`, pgvector WHERE clause).

CLI sanity check:
    python -m src.retrieve "airbag inflator rupture"
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .config import Settings, get_settings
from .embeddings import embed_query, load_model

YEAR_RE = re.compile(r"\b(20[0-3]\d)\b")
# "2020-2022", "2020 to 2022", "2020–2022" (en dash), "2020 through 2022"
YEAR_RANGE_RE = re.compile(r"\b(20[0-3]\d)\s*(?:-|–|—|to|through|thru)\s*(20[0-3]\d)\b")

# Words people use for a make -> the make string in the NHTSA data
MAKE_ALIASES = {
    "chevy": "CHEVROLET", "chevrolet": "CHEVROLET", "gmc": "GMC", "buick": "BUICK",
    "cadillac": "CADILLAC", "ford": "FORD", "toyota": "TOYOTA", "honda": "HONDA", "tesla": "TESLA",
}
# Common makes that are NOT in the corpus subset. If a question is only about
# these, the honest answer is "not in my data", whatever the embeddings say.
OUT_OF_SCOPE_MAKES = {
    "hyundai", "kia", "nissan", "subaru", "mazda", "volkswagen", "vw", "bmw", "mercedes",
    "audi", "jeep", "dodge", "ram", "chrysler", "lexus", "acura", "lincoln", "volvo",
    "rivian", "lucid", "mitsubishi", "porsche", "jaguar", "infiniti", "genesis", "polestar",
}


@dataclass
class Filters:
    makes: list[str] = field(default_factory=list)
    year_min: int | None = None
    year_max: int | None = None
    unsupported_makes: list[str] = field(default_factory=list)  # mentioned, but not in corpus

    def is_empty(self) -> bool:
        return not self.makes and self.year_min is None and self.year_max is None

    def matches(self, rec: dict) -> bool:
        if self.makes and not set(self.makes) & set(rec["makes"]):
            return False
        if self.year_min is not None or self.year_max is not None:
            lo = self.year_min if self.year_min is not None else 0
            hi = self.year_max if self.year_max is not None else 9999
            if not any(lo <= y <= hi for y in rec["model_years"]):
                return False
        return True


def parse_filters(question: str) -> Filters:
    """Heuristically extract make and model-year constraints from a question.

    Deliberately simple and transparent (regex + alias table). An LLM-based
    query parser is a possible upgrade; measure it with the eval suite first.
    """
    q = question.lower()
    makes = sorted({make for alias, make in MAKE_ALIASES.items() if re.search(rf"\b{alias}\b", q)})

    unsupported = sorted({m for m in OUT_OF_SCOPE_MAKES if re.search(rf"\b{m}\b", q)})

    year_min = year_max = None
    if m := YEAR_RANGE_RE.search(question):
        a, b = int(m.group(1)), int(m.group(2))
        year_min, year_max = min(a, b), max(a, b)
    elif years := [int(y) for y in YEAR_RE.findall(question)]:
        year_min, year_max = min(years), max(years)
    return Filters(makes=makes, year_min=year_min, year_max=year_max, unsupported_makes=unsupported)


@dataclass
class Hit:
    record: dict
    score: float  # cosine similarity in [-1, 1]; higher is more similar

    @property
    def campaign_id(self) -> str:
        return self.record["campaign_id"]


class Retriever:
    def __init__(self, settings: Settings | None = None):
        import faiss

        self.settings = settings or get_settings()
        index_dir: Path = self.settings.index_dir
        if not (index_dir / "faiss.index").exists():
            raise FileNotFoundError(
                f"No index at {index_dir}. Build it first: python -m src.ingest build"
            )
        self.index = faiss.read_index(str(index_dir / "faiss.index"))
        with open(index_dir / "records.jsonl", encoding="utf-8") as fh:
            self.records = [json.loads(line) for line in fh]
        self.manifest = json.loads((index_dir / "manifest.json").read_text())
        if self.manifest["embedding_model"] != self.settings.embedding_model:
            raise ValueError("Index was built with a different embedding model; rebuild it.")
        # Load the embedding model now, so the first question isn't slow.
        load_model(self.settings.embedding_model)

    def search(
        self,
        question: str,
        k: int | None = None,
        filters: Filters | None = None,
        auto_filters: bool = True,
    ) -> list[Hit]:
        """Return the k most similar records that satisfy the filters.

        `filters` (explicit, e.g. from the UI) wins; otherwise, if
        `auto_filters`, constraints are parsed from the question text.
        """
        k = k or self.settings.top_k
        if filters is None and auto_filters:
            filters = parse_filters(question)

        query_vec = embed_query(self.settings.embedding_model, question)
        # Score every document (exact search over the whole index)...
        scores, ids = self.index.search(query_vec, self.index.ntotal)
        hits: list[Hit] = []
        for score, idx in zip(scores[0], ids[0], strict=True):
            rec = self.records[int(idx)]
            # ...then keep the best k that pass the metadata filters.
            if filters is None or filters.is_empty() or filters.matches(rec):
                hits.append(Hit(record=rec, score=float(score)))
                if len(hits) == k:
                    break
        return hits


def _main() -> None:
    question = " ".join(sys.argv[1:]) or "airbag inflator rupture"
    retriever = Retriever()
    print(f"Q: {question}\nFilters: {parse_filters(question)}\n")
    for hit in retriever.search(question):
        r = hit.record
        vehicles = ", ".join(f"{v['make']} {v['model']}" for v in r["vehicles"][:4])
        print(f"{hit.score:.3f}  {hit.campaign_id}  {vehicles}  [{'; '.join(r['components'])}]")
        print(f"        {r['summary'][:160]}...")


if __name__ == "__main__":
    _main()
