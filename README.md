# docs-rag-mcp

An [MCP](https://modelcontextprotocol.io) server that turns a folder of Markdown or text
documents into a searchable knowledge base for AI assistants. It does retrieval-augmented
generation (RAG): it finds the most relevant passages for a question and returns them with
citations, optionally asking an LLM to write the final answer.

Works with any MCP client (Claude Desktop, Cursor, VS Code and others). It needs **no API key**
to run: without one, it returns cited passages and the client's own model answers from them.

## Features

- **Three MCP tools**: `ingest_folder`, `search_docs`, `answer_question`
- **Heading-aware chunking** with overlapping windows, so answers on a chunk boundary are not lost
- **BM25 ranking** implemented from scratch: no vector database or embedding API needed
- **Cited answers**: every passage carries its source file and section heading
- **Optional LLM step** through any OpenAI-compatible API, with retries and exponential
  backoff on HTTP 429 and 5xx errors
- **Tested**: unit tests for chunking, ranking and the service layer, run in CI on every push

## How it works

```
 folder of .md/.txt ──► chunker ──► BM25 index ──► top-k passages ──► (optional) LLM ──► cited answer
                         │                              ▲
                         └── heading + overlap ─────────┘
            MCP tools: ingest_folder · search_docs · answer_question
```

| Module | Responsibility |
| --- | --- |
| `chunker.py` | Splits documents by Markdown heading, then into overlapping word windows |
| `index.py` | Tokenises text and ranks chunks with Okapi BM25 |
| `llm.py` | Builds a cited prompt and calls an OpenAI-compatible chat API (optional) |
| `server.py` | Exposes the tools over MCP (stdio transport) |

## Quick start

```bash
git clone https://github.com/kishorrebharath/docs-rag-mcp.git
cd docs-rag-mcp
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                               # run the tests
docs-rag-mcp --docs examples/docs                    # start the server (stdio)
```

### Use it from Claude Desktop

Add this to `claude_desktop_config.json`, then restart Claude Desktop:

```json
{
  "mcpServers": {
    "docs-rag": {
      "command": "docs-rag-mcp",
      "args": ["--docs", "/absolute/path/to/your/notes"]
    }
  }
}
```

Then ask, for example: *"Using docs-rag, how should I handle duplicate webhook events?"*

### Optional: generate answers with an LLM

```bash
export OPENAI_API_KEY=...                 # any OpenAI-compatible provider
export OPENAI_BASE_URL=https://...        # optional, defaults to OpenAI
export DOCS_RAG_MODEL=gpt-4o-mini         # optional
```

## Example

`search_docs("what to do when the token expired 401")` on the bundled `examples/docs`:

```json
[{"rank": 1, "source": "oauth-integrations.md", "heading": "Token refresh",
  "score": 4.548, "text": "Access tokens usually expire after about an hour. When an API call fails with HTTP 401 ..."}]
```

## Design notes

- **Why BM25 instead of embeddings?** It is fast, deterministic, free to run and strong on
  technical text full of exact terms (error codes, API names). Swapping in embeddings later
  only means replacing `BM25Index` behind the same `search()` interface.
- **Why keep the LLM optional?** MCP clients already have a model. Returning cited passages
  keeps the server cheap and lets the client's model do the writing.
- **Service layer separate from MCP**: `DocsService` holds the logic, so it is tested
  directly without starting a server.

## Roadmap

- Hybrid search (BM25 + embeddings) with reranking
- PDF ingestion
- Retrieval evaluation set (recall@k on labelled questions)

## License

MIT
