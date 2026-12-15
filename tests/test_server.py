from pathlib import Path

import pytest

from docs_rag_mcp import llm
from docs_rag_mcp.server import DocsService, build_server

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "docs"


@pytest.fixture
def service():
    svc = DocsService()
    svc.ingest(str(EXAMPLES))
    return svc


def test_ingest_reports_counts(service):
    message = DocsService().ingest(str(EXAMPLES))
    assert message.startswith("Indexed ") and "files" in message


def test_search_returns_ranked_passages(service):
    results = service.search("token expired 401")
    assert results[0]["rank"] == 1
    assert results[0]["source"] == "oauth-integrations.md"
    assert {"source", "heading", "score", "text"} <= results[0].keys()


def test_search_before_ingest_explains_what_to_do():
    with pytest.raises(ValueError, match="ingest_folder"):
        DocsService().search("anything")


def test_answer_without_api_key_returns_cited_context(service, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    result = service.answer("How should webhook retries work?")
    assert result["answer"] is None
    assert "[1]" in result["context"]
    assert result["sources"][0].startswith("[1] ")


def test_answer_uses_llm_when_configured(service, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    captured = {}

    def fake_generate(question, results):
        captured["prompt"] = llm.build_prompt(question, results)
        return "Retry with exponential backoff [1]."

    monkeypatch.setattr("docs_rag_mcp.server.generate_answer", fake_generate)
    result = service.answer("How should webhook retries work?")
    assert result["answer"] == "Retry with exponential backoff [1]."
    assert "Question: How should webhook retries work?" in captured["prompt"]


def test_answer_with_no_matches(service):
    assert service.answer("zzzz qqqq")["sources"] == []


async def test_server_registers_tools():
    tools = await build_server(DocsService()).list_tools()
    assert {t.name for t in tools} == {"ingest_folder", "search_docs", "answer_question"}
