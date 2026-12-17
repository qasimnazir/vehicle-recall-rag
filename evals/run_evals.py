"""Evaluation harness: golden questions -> metrics -> MLflow (+ optional CI gate).

What gets measured, and why:

  Retrieval (answerable questions only)
    hit_at_k        any expected recall ID appears in the top-k     -> "did we find it?"
    recall_at_k     share of expected IDs that appear in the top-k  -> "did we find all of it?"
    mrr             1/rank of the first expected ID                  -> "how high did it rank?"
  Answering
    answer_rate             answerable questions that were NOT refused (1 - false refusals)
    citation_hit_rate       answered questions citing at least one expected ID
    unsupported_citation_rate  answers where the guardrail had to strip a citation to a
                               record that was never retrieved (hallucination signal)
    faithfulness_overlap    share of the answer's content words found in the cited
                            records. Cheap and crude: it rewards copying and can't see
                            meaning. Use --judge for an LLM-as-judge score as well.
  Safety
    refusal_accuracy  questions that SHOULD be refused (out of scope / not in data) and were

Usage:
    python -m evals.run_evals                                   # default config
    python -m evals.run_evals --k 8 --run-name k8
    EMBEDDING_MODEL=BAAI/bge-small-en-v1.5 python -m evals.run_evals --run-name bge
    python -m evals.run_evals --check-baseline evals/baseline.json   # CI gate
    LLM_PROVIDER=anthropic python -m evals.run_evals --judge         # costs API credits
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from src.config import ROOT, get_settings
from src.generate import RagPipeline

GOLDEN = ROOT / "evals" / "golden.jsonl"
RESULTS_DIR = ROOT / "evals" / "results"

STOPWORDS = set(
    "a an the and or of to in on for with by at from is are was were be been may can could "
    "this that these those it its as if not no do does did has have had which what when "
    "how why who will would should their there they them your you i we our recall recalls "
    "recalled vehicles vehicle certain found relevant records nhtsa".split()
)


def load_golden(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip() and not line.startswith("//")]


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9][a-z0-9\-\.]*[a-z0-9]", text.lower()) if w not in STOPWORDS}


def overlap_faithfulness(answer: str, cited_records: list[dict]) -> float:
    words = content_words(re.sub(r"\[[^\]]*\]", " ", answer))  # ignore [citation] tokens
    if not words:
        return 0.0
    source = content_words(" ".join(json.dumps(r) for r in cited_records))
    return len(words & source) / len(words)


def judge_faithfulness(question: str, answer: str, cited_records: list[dict], model: str) -> float:
    """LLM-as-judge: 1.0 if every claim is supported by the cited records, else 0.0."""
    import anthropic

    from src.generate import format_record

    client = anthropic.Anthropic()
    prompt = (
        "You are grading a RAG system. Given source records and an answer, reply with exactly "
        "SUPPORTED if every factual claim in the answer is stated in the records, otherwise "
        "UNSUPPORTED.\n\n<records>\n" + "\n\n".join(format_record(r) for r in cited_records) +
        f"\n</records>\n\nQuestion: {question}\n\nAnswer:\n{answer}"
    )
    resp = client.messages.create(
        model=model, max_tokens=2000, output_config={"effort": "low"},
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in resp.content if b.type == "text").strip().upper()
    return 1.0 if text.startswith("SUPPORTED") else 0.0


def evaluate(pipeline: RagPipeline, golden: list[dict], k: int, judge_model: str | None) -> tuple[dict, list[dict]]:
    by_id = {r["campaign_id"]: r for r in pipeline.retriever.records}
    rows = []
    for item in golden:
        t0 = time.time()
        res = pipeline.ask(item["question"], k=k)
        latency = time.time() - t0
        retrieved = [r["campaign_id"] for r in res.retrieved]
        expected = item.get("expected_ids", [])
        row = {
            "id": item["id"],
            "question": item["question"],
            "should_refuse": item.get("should_refuse", False),
            "expected_ids": expected,
            "retrieved_ids": retrieved,
            "cited_ids": res.cited_ids,
            "refused": res.refused,
            "flags": res.guardrail_flags,
            "answer": res.answer,
            "latency_s": round(latency, 3),
        }
        if not row["should_refuse"]:
            ranks = [retrieved.index(e) + 1 for e in expected if e in retrieved]
            row["hit"] = float(bool(ranks))
            row["recall"] = len(ranks) / len(expected) if expected else 0.0
            row["rr"] = 1.0 / min(ranks) if ranks else 0.0
            if not res.refused:
                cited_recs = [by_id[c] for c in res.cited_ids if c in by_id]
                row["citation_hit"] = float(bool(set(res.cited_ids) & set(expected)))
                row["faithfulness_overlap"] = overlap_faithfulness(res.answer, cited_recs)
                if judge_model:
                    row["faithfulness_judge"] = judge_faithfulness(item["question"], res.answer, cited_recs, judge_model)
        row["unsupported_citation"] = float(any(f.startswith("removed_unsupported") for f in res.guardrail_flags))
        rows.append(row)

    def mean(key: str, subset: list[dict]) -> float:
        vals = [r[key] for r in subset if key in r]
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    answerable = [r for r in rows if not r["should_refuse"]]
    refusable = [r for r in rows if r["should_refuse"]]
    answered = [r for r in answerable if not r["refused"]]
    metrics = {
        "hit_at_k": mean("hit", answerable),
        "recall_at_k": mean("recall", answerable),
        "mrr": mean("rr", answerable),
        "answer_rate": round(len(answered) / len(answerable), 4) if answerable else 0.0,
        "citation_hit_rate": mean("citation_hit", answered),
        "unsupported_citation_rate": mean("unsupported_citation", rows),
        "faithfulness_overlap": mean("faithfulness_overlap", answered),
        "refusal_accuracy": round(sum(r["refused"] for r in refusable) / len(refusable), 4) if refusable else 0.0,
        "mean_latency_s": mean("latency_s", rows),
    }
    if judge_model:
        metrics["faithfulness_judge"] = mean("faithfulness_judge", answered)
    return metrics, rows


# Metrics where LOWER is better; everything else in a baseline is higher-is-better.
LOWER_IS_BETTER = {"unsupported_citation_rate", "mean_latency_s"}


def check_baseline(metrics: dict, baseline_path: Path) -> list[str]:
    baseline = json.loads(baseline_path.read_text())
    tol = baseline.get("tolerance", 0.02)
    failures = []
    for name, floor in baseline["metrics"].items():
        got = metrics.get(name)
        if got is None:
            continue
        if name in LOWER_IS_BETTER:
            if got > floor + tol:
                failures.append(f"{name}: {got} > baseline {floor} (+{tol})")
        elif got < floor - tol:
            failures.append(f"{name}: {got} < baseline {floor} (-{tol})")
    return failures


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, help="top-k (default: TOP_K setting)")
    ap.add_argument("--golden", type=Path, default=GOLDEN)
    ap.add_argument("--limit", type=int, help="only the first N questions (fast smoke run)")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--judge", action="store_true", help="add LLM-as-judge faithfulness (needs API key)")
    ap.add_argument("--judge-model", default="claude-haiku-5-5")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--check-baseline", type=Path, help="exit 1 if metrics regress below this file")
    ap.add_argument("--write-baseline", type=Path, help="save this run's metrics as the new baseline")
    args = ap.parse_args()

    settings = get_settings(**({"top_k": args.k} if args.k else {}))
    golden = load_golden(args.golden)[: args.limit]
    pipeline = RagPipeline(settings)
    run_name = args.run_name or f"{settings.llm_provider}-k{settings.top_k}-{time.strftime('%Y%m%d-%H%M%S')}"

    print(f"Evaluating {len(golden)} questions | {settings.embedding_model} | k={settings.top_k} | {settings.llm_provider}")
    metrics, rows = evaluate(pipeline, golden, settings.top_k, args.judge_model if args.judge else None)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_file = RESULTS_DIR / f"{run_name}.jsonl"
    with open(results_file, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")

    print("\n| metric | value |\n|---|---|")
    for name, value in metrics.items():
        print(f"| {name} | {value} |")
    misses = [r["id"] for r in rows if not r["should_refuse"] and not r.get("hit")]
    wrong_refusals = [r["id"] for r in rows if r["should_refuse"] and not r["refused"]]
    print(f"\nRetrieval misses: {misses or 'none'}\nShould-refuse but answered: {wrong_refusals or 'none'}")
    print(f"Per-question results: {results_file.relative_to(ROOT)}")

    if not args.no_mlflow:
        import mlflow

        mlflow.set_experiment("vehicle-recall-rag")
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({**settings.as_params(), "n_questions": len(golden)})
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(results_file))
        print("Logged to MLflow (view with: mlflow ui)")

    if args.write_baseline:
        payload = {"tolerance": 0.02, "config": settings.as_params(), "metrics": {
            k: v for k, v in metrics.items() if k != "mean_latency_s"}}
        args.write_baseline.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Wrote baseline -> {args.write_baseline}")

    if args.check_baseline:
        failures = check_baseline(metrics, args.check_baseline)
        if failures:
            print("\nREGRESSION vs baseline:\n  " + "\n  ".join(failures))
            sys.exit(1)
        print("\nNo regression vs baseline.")


if __name__ == "__main__":
    main()
