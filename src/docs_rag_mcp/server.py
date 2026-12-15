"""MCP server exposing document search and question answering as tools.

Run it with ``docs-rag-mcp --docs ./my-notes`` (stdio transport), then add it to
any MCP client such as Claude Desktop or Cursor.
"""

from __future__ import annotations

import argparse
import os

from mcp.server.mcpserver import MCPServer

from .chunker import load_folder
from .index import BM25Index
from .llm import generate_answer, llm_configured


class DocsService:
    """Holds the current index; kept separate from MCP so it is easy to test."""

    def __init__(self) -> None:
        self.index: BM25Index | None = None
        self.folder: str | None = None

    def ingest(self, folder: str) -> str:
        chunks = load_folder(folder)
        self.index = BM25Index(chunks)
        self.folder = folder
        files = len({c.source for c in chunks})
        return f"Indexed {len(chunks)} chunks from {files} files in {folder}."

    def _require_index(self) -> BM25Index:
        if self.index is None:
            raise ValueError("No documents indexed yet. Call ingest_folder first.")
        return self.index

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        results = self._require_index().search(query, top_k=max(1, min(top_k, 20)))
        return [
            {
                "rank": n,
                "source": r.chunk.source,
                "heading": r.chunk.heading,
                "score": round(r.score, 3),
                "text": r.chunk.text,
            }
            for n, r in enumerate(results, start=1)
        ]

    def answer(self, question: str, top_k: int = 4) -> dict:
        results = self._require_index().search(question, top_k=top_k)
        sources = [f"[{n}] {r.chunk.source}" for n, r in enumerate(results, start=1)]
        if not results:
            return {"answer": "No relevant passages found in the indexed documents.", "sources": []}
        if not llm_configured():
            # No API key: hand back cited passages and let the client's model answer.
            passages = "\n\n".join(f"[{n}] {r.chunk.text}" for n, r in enumerate(results, start=1))
            return {"answer": None, "context": passages, "sources": sources}
        return {"answer": generate_answer(question, results), "sources": sources}


def build_server(service: DocsService | None = None) -> MCPServer:
    service = service or DocsService()
    server = MCPServer(
        name="docs-rag-mcp",
        instructions=(
            "Search and answer questions over a local folder of Markdown/text documents. "
            "Call ingest_folder once, then search_docs or answer_question."
        ),
    )

    @server.tool()
    def ingest_folder(folder: str) -> str:
        """Index every .md, .txt and .rst file under a folder (replaces the current index)."""
        return service.ingest(folder)

    @server.tool()
    def search_docs(query: str, top_k: int = 5) -> list[dict]:
        """Return the most relevant passages for a query, ranked with BM25."""
        return service.search(query, top_k)

    @server.tool()
    def answer_question(question: str) -> dict:
        """Answer a question from the indexed documents, citing the passages used."""
        return service.answer(question)

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="MCP server for RAG over local documents")
    parser.add_argument("--docs", default=os.environ.get("DOCS_RAG_FOLDER"), help="folder to index at start-up")
    args = parser.parse_args()

    service = DocsService()
    if args.docs:
        service.ingest(args.docs)
    build_server(service).run(transport="stdio")


if __name__ == "__main__":
    main()
