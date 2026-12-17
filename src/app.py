"""Web app: a FastAPI JSON API plus a Gradio UI mounted on the same server.

    GET  /health   liveness + which index/backend is loaded (used by Cloud Run)
    POST /ask      {"question": "...", "make": "FORD", "year_min": 2020, ...}
    GET  /ui       Gradio chat-style UI (/ redirects here)

Run locally:
    uvicorn src.app:app --reload --port 8080
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from functools import lru_cache

import gradio as gr
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from .config import DEFAULT_MAKES
from .generate import RagPipeline
from .retrieve import Filters


@lru_cache(maxsize=1)
def get_pipeline() -> RagPipeline:
    """Load the model + index once per process (first request, or at startup)."""
    return RagPipeline()


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    make: str | None = Field(None, description="Restrict to one make, e.g. FORD")
    year_min: int | None = Field(None, ge=1990, le=2035)
    year_max: int | None = Field(None, ge=1990, le=2035)
    k: int | None = Field(None, ge=1, le=20)


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Pay the model-loading cost at boot, not on the first user's request.
    if os.environ.get("SKIP_WARMUP") != "1":
        get_pipeline()
    yield


app = FastAPI(title="Vehicle Recall RAG Assistant", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    p = get_pipeline()
    return {
        "status": "ok",
        "backend": p.backend.name,
        "embedding_model": p.retriever.manifest["embedding_model"],
        "n_docs": p.retriever.manifest["n_docs"],
    }


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    filters = None
    if req.make or req.year_min or req.year_max:  # explicit filters override auto-parsing
        filters = Filters(
            makes=[req.make.upper()] if req.make else [],
            year_min=req.year_min,
            year_max=req.year_max,
        )
    return get_pipeline().ask(req.question, filters=filters, k=req.k).to_dict()


@app.get("/")
def root() -> RedirectResponse:
    return RedirectResponse(url="/ui")


# --------------------------------------------------------------------------- UI

def _ui_answer(question: str, make: str, year_min: float | None, year_max: float | None):
    filters = None
    if make != "Any" or year_min or year_max:
        filters = Filters(
            makes=[] if make == "Any" else [make],
            year_min=int(year_min) if year_min else None,
            year_max=int(year_max) if year_max else None,
        )
    result = get_pipeline().ask(question, filters=filters)
    status = "Refused" if result.refused else f"Cited: {', '.join(result.cited_ids)}"
    sources = "\n".join(f"{r['campaign_id']}  score={r['score']:.3f}" for r in result.retrieved)
    return result.answer, status, sources or "(none)"


with gr.Blocks(title="Vehicle Recall RAG Assistant") as demo:
    gr.Markdown(
        "# Vehicle Recall RAG Assistant\n"
        "Answers are grounded in public NHTSA recall records (model years 2018-2024, selected makes) "
        "and cite recall IDs. If the records don't support an answer, it refuses."
    )
    with gr.Row():
        q = gr.Textbox(label="Question", placeholder="What brake recalls affected 2021 Chevrolet Silverado trucks?", scale=4)
    with gr.Row():
        make = gr.Dropdown(["Any", *DEFAULT_MAKES], value="Any", label="Make (optional)")
        ymin = gr.Number(label="Model year from (optional)", precision=0)
        ymax = gr.Number(label="Model year to (optional)", precision=0)
    btn = gr.Button("Ask", variant="primary")
    answer = gr.Markdown(label="Answer")
    status = gr.Textbox(label="Guardrail status")
    sources = gr.Textbox(label="Retrieved records", lines=6)
    btn.click(_ui_answer, [q, make, ymin, ymax], [answer, status, sources])
    q.submit(_ui_answer, [q, make, ymin, ymax], [answer, status, sources])

app = gr.mount_gradio_app(app, demo, path="/ui")
