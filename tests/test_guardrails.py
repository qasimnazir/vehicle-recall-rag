"""Unit tests for the guardrails, using a fake retriever and fake LLM.

No model download, no index, no API key: these run in a second and pin down the
behaviour that matters most (when we refuse, and what we let the LLM cite).
"""

from src.config import get_settings
from src.generate import REFUSAL_SENTINEL, RagPipeline, enforce_citations
from src.retrieve import Hit


def rec(cid: str, make: str = "FORD", years=(2021,)) -> dict:
    return {
        "campaign_id": cid, "makes": [make], "model_years": list(years),
        "vehicles": [{"make": make, "model": "EXPLORER", "years": list(years)}],
        "components": ["SERVICE BRAKES"], "summary": "Brake hose may leak.",
        "consequence": "Reduced braking.", "remedy": "Dealers will replace the hose.",
    }


class FakeRetriever:
    def __init__(self, hits):
        self.hits = hits
        self.records = [h.record for h in hits]

    def search(self, question, k=None, filters=None):
        return self.hits


class FakeBackend:
    name = "fake"

    def __init__(self, reply: str):
        self.reply = reply
        self.called = False

    def answer(self, question, hits):
        self.called = True
        return self.reply


def make_pipeline(hits, reply, min_score=0.4):
    settings = get_settings(min_score=min_score)
    return RagPipeline(settings, retriever=FakeRetriever(hits), backend=FakeBackend(reply))


def test_enforce_citations_strips_ids_that_were_not_retrieved():
    text, valid, flags = enforce_citations("Brakes [21V111000] and airbags [99V999999].", {"21V111000"})
    assert valid == ["21V111000"]
    assert "99V999999" not in text
    assert flags == ["removed_unsupported_citation:99V999999"]


def test_enforce_citations_accepts_alphanumeric_campaign_ids():
    _, valid, _ = enforce_citations("Latch issue [21V00B000].", {"21V00B000"})
    assert valid == ["21V00B000"]


def test_low_retrieval_score_refuses_without_calling_llm():
    p = make_pipeline([Hit(rec("21V111000"), 0.2)], "irrelevant")
    out = p.ask("brake hose leak on ford explorer?")
    assert out.refused and "low_retrieval_score" in out.guardrail_flags
    assert not p.backend.called


def test_no_hits_refuses():
    out = make_pipeline([], "irrelevant").ask("2015 Ford F-150 recalls?")
    assert out.refused and "no_hits" in out.guardrail_flags


def test_grounded_answer_passes_with_valid_citation():
    out = make_pipeline([Hit(rec("21V111000"), 0.8)], "The brake hose may leak [21V111000].").ask("brake hose?")
    assert not out.refused
    assert out.cited_ids == ["21V111000"]


def test_answer_citing_only_unretrieved_ids_is_refused():
    out = make_pipeline([Hit(rec("21V111000"), 0.8)], "It leaks [20V000001].").ask("brake hose?")
    assert out.refused
    assert "no_valid_citations" in out.guardrail_flags


def test_model_sentinel_becomes_refusal():
    out = make_pipeline([Hit(rec("21V111000"), 0.8)], f"{REFUSAL_SENTINEL}: no record covers 2030.").ask("brake hose?")
    assert out.refused and out.refusal_reason == "no record covers 2030."


def test_out_of_scope_make_refuses_before_retrieval():
    p = make_pipeline([Hit(rec("21V111000"), 0.9)], "irrelevant")
    out = p.ask("Any recalls on the 2021 Hyundai Tucson?")
    assert out.refused and "out_of_scope_make" in out.guardrail_flags
    assert not p.backend.called
