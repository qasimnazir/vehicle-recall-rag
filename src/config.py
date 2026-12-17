"""Central configuration.

Every tunable knob lives here and can be overridden with an environment
variable (or a local `.env` file). Keeping config in one place makes eval runs
reproducible: run_evals.py logs these exact values to MLflow as parameters.
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

try:  # optional: load a local .env during development (never committed)
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parent.parent

# Makes kept in the corpus subset. GM brands first (the target employer), plus a
# few others so retrieval has to discriminate between manufacturers.
DEFAULT_MAKES = ("CHEVROLET", "GMC", "BUICK", "CADILLAC", "FORD", "TOYOTA", "HONDA", "TESLA")


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def slugify(text: str) -> str:
    """'BAAI/bge-small-en-v1.5' -> 'baai-bge-small-en-v1-5' (safe folder name)."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


@dataclass(frozen=True)
class Settings:
    # --- Data ----------------------------------------------------------------
    raw_zip: Path = ROOT / "data" / "raw" / "FLAT_RCL_POST_2010.zip"
    snapshot: Path = ROOT / "data" / "snapshot" / "recalls_2018_2024.jsonl.gz"
    makes: tuple[str, ...] = DEFAULT_MAKES
    year_min: int = 2018
    year_max: int = 2024

    # --- Embeddings / index ----------------------------------------------------
    embedding_model: str = field(
        default_factory=lambda: _env("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    index_root: Path = ROOT / "artifacts" / "index"

    # --- Retrieval -------------------------------------------------------------
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "6")))
    # Guardrail: if the best cosine similarity is below this, refuse instead of
    # asking the LLM to answer from weak evidence. Tune it with the eval suite.
    min_score: float = field(default_factory=lambda: float(_env("MIN_SCORE", "0.42")))

    # --- Generation ------------------------------------------------------------
    # "anthropic" calls Claude; "extractive" is a deterministic, offline
    # baseline (no API key) used by CI and for comparison.
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "extractive"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "claude-opus-5-5"))

    @property
    def index_dir(self) -> Path:
        """Each embedding model gets its own index folder, so configs can be compared."""
        return self.index_root / slugify(self.embedding_model)

    def as_params(self) -> dict:
        """Flat dict of the settings that matter for an experiment (for MLflow)."""
        d = asdict(self)
        return {
            k: (str(v) if isinstance(v, (Path, tuple)) else v)
            for k, v in d.items()
            if k not in {"raw_zip", "snapshot", "index_root"}
        }


def get_settings(**overrides) -> Settings:
    """Build settings from env vars, with explicit keyword overrides on top."""
    return Settings(**overrides)
