from pathlib import Path

import pytest

from docrag.ingest import load_directory
from docrag.qa import RagAssistant
from docrag.retriever import HybridRetriever

DOCS = Path(__file__).resolve().parents[1] / "docs_demo"


@pytest.fixture(scope="module")
def assistant():
    chunks = load_directory(DOCS)
    return RagAssistant(HybridRetriever(chunks))


def test_load_directory_loads_all_demo_docs():
    chunks = load_directory(DOCS)
    sources = {c.source for c in chunks}
    expected = {p.name for p in DOCS.glob("*.md")}
    assert sources == expected and len(sources) == 3
    assert len(chunks) >= 9


def test_grounded_answer_includes_citation(assistant):
    ans = assistant.ask("Как часто проводится ротация API-ключей?")
    assert ans.grounded is True
    assert "90 дней" in ans.text
    assert ans.citations and ans.citations[0].startswith("02_access_security.md")


def test_unanswerable_question_is_refused(assistant):
    ans = assistant.ask("Какая завтра погода в Сочи?")
    assert ans.grounded is False
    assert ans.reason == "low_confidence"
    assert ans.citations == []


def test_empty_question_is_refused(assistant):
    ans = assistant.ask("   ")
    assert ans.grounded is False and ans.reason == "empty"


def test_llm_no_evidence_marker_triggers_refusal():
    class NoEvidenceGen:
        def generate(self, question, hits):
            return "[NO_EVIDENCE]"

    chunks = load_directory(DOCS)
    ans = RagAssistant(HybridRetriever(chunks), generator=NoEvidenceGen()).ask("Сколько дней возврат товара?")
    assert ans.grounded is False and ans.reason == "llm_no_evidence"
