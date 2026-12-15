"""docs-rag-mcp: retrieval-augmented question answering over local docs, served via MCP."""

from .chunker import Chunk, chunk_text, load_folder
from .index import BM25Index, SearchResult, tokenize

__all__ = ["BM25Index", "Chunk", "SearchResult", "chunk_text", "load_folder", "tokenize"]
__version__ = "0.1.0"
