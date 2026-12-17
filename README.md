# Vehicle Recall RAG Assistant

Ask a question about U.S. vehicle safety recalls, get an answer grounded in public NHTSA recall
records with the recall IDs cited, or a refusal when the records don't support an answer. Every change
is scored against a golden question set, tracked in MLflow and gated in CI.

> Status: **scaffold**. The pipeline, guardrails, eval harness, Docker image and CI are in place and run
> locally with the offline backend. See [Your checklist](#your-checklist) for what's left.

## Architecture

```mermaid
flowchart LR
    A[NHTSA flat file<br/>FLAT_RCL_POST_2010.zip] -->|src.ingest snapshot<br/>filter + merge per campaign| B[(Pinned snapshot<br/>988 recalls, committed)]
    B -->|src.ingest build<br/>HF sentence-transformers| C[(FAISS index<br/>+ records)]
    Q[Question] --> P[parse filters<br/>make / model year]
    P --> G0{Make in corpus?}
    G0 -- no --> R[Refuse]
    G0 -- yes --> S[Retriever<br/>filter, then cosine top-k]
    C --> S
    S --> G1{best score >= MIN_SCORE?}
    G1 -- no --> R
    G1 -- yes --> L[LLM backend<br/>Claude, or offline extractive]
    L --> G2{every cited ID was retrieved?<br/>any valid citation left?}
    G2 -- no --> R
    G2 -- yes --> ANS[Answer + recall IDs]
    subgraph Evals
      GS[golden.jsonl] --> E[run_evals.py] --> M[(MLflow)]
      E --> GATE{>= baseline?}
    end
```

| Piece | File | Notes |
|---|---|---|
| Config | `src/config.py` | Every knob, overridable by env var. Logged to MLflow per run. |
| Ingest | `src/ingest.py` | Raw file → snapshot (filter + one record per campaign) → documents → embeddings → FAISS. |
| Embeddings | `src/embeddings.py` | Hugging Face `sentence-transformers`, CPU. Handles the BGE query prefix. |
| Retrieval | `src/retrieve.py` | Make / year filters parsed from the question, exact cosine search, top-k. |
| Generation | `src/generate.py` | Prompt, LLM backends, and the guardrails. |
| App | `src/app.py` | FastAPI (`/ask`, `/health`) + Gradio UI at `/ui`. |
| Evals | `evals/run_evals.py`, `evals/golden.jsonl`, `evals/baseline.json` | Metrics, MLflow logging, regression gate. |
| CI | `.github/workflows/ci.yml` | Lint, tests, build index, eval gate, Docker build + smoke test. |

### Guardrails (in code, not just in the prompt)
0. **Scope:** a question only about a make that isn't in the corpus (e.g. Hyundai) is refused before retrieval.
1. **Evidence strength:** no matching records, or best similarity below `MIN_SCORE` → refuse; the LLM is never called.
2. **Model refusal:** the prompt tells the model to answer `NOT_FOUND: ...` when the records don't answer the question.
3. **Citation check:** any recall ID the model cites that wasn't retrieved is stripped and flagged. If no valid citation remains → refuse.
4. **Prompt injection:** records are passed as data inside `<record>` tags, and the system prompt says to ignore instructions inside them.

### Two LLM backends
* `extractive` (default): no LLM. Stitches the top records' own sentences together. Free, deterministic and
  faithful by construction. CI uses it, and it's the bar an LLM has to beat.
* `anthropic`: Claude via the official SDK (`LLM_MODEL`, default `claude-opus-5-5`, low effort). Adding
  another provider means adding one class in `src/generate.py`.

## Quickstart (Windows PowerShell)

```powershell
cd vehicle-recall-rag
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
copy .env.example .env
```

Build the index (first run downloads the embedding model, ~90 MB):

```powershell
python -m src.ingest build
```

Sanity-check retrieval:

```powershell
python -m src.retrieve "airbag inflator rupture"
```

Run the app, then open http://localhost:8080/ui:

```powershell
uvicorn src.app:app --port 8080
```

Run the evals and open MLflow at http://localhost:5000:

```powershell
python -m evals.run_evals
```

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Tests and lint:

```powershell
pytest -q; ruff check .
```

To use Claude, set `LLM_PROVIDER=anthropic` in `.env` and either run `ant auth login` (browser sign-in to the
Claude Console) or set `ANTHROPIC_API_KEY` in `.env`. Never commit `.env`.

## Evaluation

`evals/golden.jsonl` holds 37 questions: 30 answerable (with expected recall IDs) and 7 that should be
refused (out-of-range year, make not in the corpus, off-topic, speculative, and a trap: a "2023 Cybertruck").

| Metric | Meaning |
|---|---|
| `hit_at_k` | An expected recall ID is in the top-k retrieved |
| `recall_at_k` | Share of expected IDs in the top-k |
| `mrr` | 1 / rank of the first expected ID |
| `answer_rate` | Answerable questions not refused (1 − false refusals) |
| `citation_hit_rate` | Answers citing at least one expected ID |
| `unsupported_citation_rate` | Answers where the guardrail stripped a citation to a non-retrieved record |
| `faithfulness_overlap` | Share of the answer's content words found in its cited records (crude, see below) |
| `faithfulness_judge` | LLM-as-judge: every claim supported by the cited records (`--judge`, costs credits) |
| `refusal_accuracy` | Should-refuse questions that were refused |

Compare configurations (each run lands in MLflow with its parameters):

```powershell
python -m evals.run_evals --run-name minilm-k6
```

```powershell
python -m evals.run_evals --k 8 --run-name minilm-k8
```

```powershell
python -m src.ingest build --embedding-model BAAI/bge-small-en-v1.5; $env:EMBEDDING_MODEL="BAAI/bge-small-en-v1.5"; python -m evals.run_evals --run-name bge-k6; Remove-Item Env:EMBEDDING_MODEL
```

**CI gate:** `evals/baseline.json` stores the offline-backend scores. CI fails if any metric drops more
than 0.02 below it. Raise the baseline deliberately, in the same commit as the improvement.

### Results
_Fill in from your own runs (MLflow screenshot + this table)._

| Config | Backend | hit@k | MRR | refusal acc. | faithfulness (judge) | Notes |
|---|---|---|---|---|---|---|
| MiniLM, k=6 | extractive | | | | n/a | baseline |
| bge-small, k=6 | extractive | | | | n/a | |
| MiniLM, k=6 | Claude | | | | | |

**Winner and why:** _TODO_

## Limitations (be upfront about these)
* The golden set is small, and its questions were written while looking at the records, so retrieval
  scores are optimistic. Harder paraphrases and multi-recall questions would lower them.
* `faithfulness_overlap` rewards copying words and can't judge meaning. Treat it as a smoke alarm; use
  `--judge` for a better (but still imperfect, and model-dependent) signal.
* `MIN_SCORE` is tied to the embedding model: similarity scales differ between models, so re-tune it
  whenever the model changes.
* Make / year filters come from a regex. Model names ("Silverado") aren't parsed as filters yet.
* One document per recall: long recalls get truncated by the embedding model (MiniLM reads ~256 tokens).
* Corpus: 8 makes, model years 2018–2024. Not legal or safety advice; check nhtsa.gov/recalls by VIN.

## Your checklist
Steps that need your accounts, keys or judgment. Everything else is done.

- [ ] **Create the GitHub repo and push** (the GitHub CLI isn't installed on this machine). Create an
      empty public repo named `vehicle-recall-rag` at https://github.com/new (no README, no license), then:
      `git remote add origin https://github.com/<you>/vehicle-recall-rag.git` and `git push -u origin main`.
- [ ] **Watch the first CI run** on GitHub (Actions tab). The Docker build job is the first real test of
      the Dockerfile, since Docker isn't installed on this machine.
- [ ] **Make the golden set yours:** read every question in `evals/golden.jsonl`, rewrite some in your own
      words, add 5-10 harder ones (paraphrases, multi-recall, model-name questions), then re-run evals and
      `--write-baseline`.
- [ ] **Claude access:** `ant auth login` (or create an API key in the Claude Console), set
      `LLM_PROVIDER=anthropic`, try 10 questions by hand in the UI, then run
      `python -m evals.run_evals --judge`.
- [ ] **Compare two configurations** (MiniLM vs bge-small, or k=6 vs k=8), screenshot MLflow, fill in the
      Results table and the winner.
- [ ] **Tune `MIN_SCORE`** per embedding model using the eval's refusal accuracy vs answer rate.
- [ ] **Deploy** to Cloud Run or Azure Container Apps: follow [docs/DEPLOY.md](docs/DEPLOY.md). Budget
      alert first. Add the URL below.
- [ ] Optional: add `ANTHROPIC_API_KEY` as a GitHub Actions secret and run the workflow by hand with
      "llm_eval" ticked.
- [ ] Stretch: small NetworkX graph (make/model → component → recall) and one paragraph on what it added.

## Demo
_URL goes here after deploying._

## Data
Public NHTSA recall data, see [data/README.md](data/README.md).
