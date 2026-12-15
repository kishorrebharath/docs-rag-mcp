from docs_rag_mcp.chunker import Chunk
from docs_rag_mcp.index import BM25Index, tokenize


def make(source, text, heading=""):
    return Chunk(source=source, heading=heading, text=text, position=0)


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("How do I Refresh an OAuth token?") == ["do", "i", "refresh", "oauth", "token"]


def test_most_relevant_chunk_ranks_first():
    index = BM25Index(
        [
            make("auth.md", "Refresh the OAuth access token before it expires using the refresh token."),
            make("billing.md", "Invoices are generated on the first day of every month."),
            make("intro.md", "This guide covers authentication, billing and webhooks."),
        ]
    )
    results = index.search("how to refresh oauth token")
    assert results[0].chunk.source == "auth.md"
    assert all(r.score > 0 for r in results)


def test_heading_text_is_searchable():
    index = BM25Index([make("a.md", "Use exponential backoff.", heading="Rate limits"), make("b.md", "Other text.")])
    assert index.search("rate limits")[0].chunk.source == "a.md"


def test_no_match_returns_empty_list():
    index = BM25Index([make("a.md", "alpha beta")])
    assert index.search("gamma") == []
    assert index.search("") == []


def test_top_k_limits_results():
    index = BM25Index([make(f"{i}.md", "webhook retry") for i in range(10)])
    assert len(index.search("webhook", top_k=3)) == 3
    assert index.search("webhook", top_k=0) == []


def test_empty_index_is_safe():
    index = BM25Index([])
    assert len(index) == 0
    assert index.search("anything") == []
