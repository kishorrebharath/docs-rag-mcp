"""Optional answer generation through any OpenAI-compatible chat API.

Nothing here is required: without ``OPENAI_API_KEY`` the server still returns
the retrieved passages, and the MCP client's own model can answer from them.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

from .index import SearchResult

SYSTEM_PROMPT = (
    "Answer the question using only the numbered context passages. "
    "Cite passages like [1] or [2]. If the context does not contain the answer, "
    "say you don't know instead of guessing."
)


def build_prompt(question: str, results: list[SearchResult]) -> str:
    """Format retrieved chunks as numbered, cited context for the model."""
    blocks = []
    for n, r in enumerate(results, start=1):
        where = f"{r.chunk.source}" + (f" > {r.chunk.heading}" if r.chunk.heading else "")
        blocks.append(f"[{n}] ({where})\n{r.chunk.text}")
    return "Context:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def llm_configured() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))


def generate_answer(
    question: str,
    results: list[SearchResult],
    retries: int = 2,
    timeout: float = 30.0,
) -> str:
    """Call the chat-completions endpoint, retrying on rate limits and 5xx errors."""
    api_key = os.environ["OPENAI_API_KEY"]
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("DOCS_RAG_MODEL", "gpt-4o-mini")
    body = json.dumps(
        {
            "model": model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(question, results)},
            ],
        }
    ).encode()
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )

    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.load(response)
            return payload["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as err:
            retryable = err.code == 429 or err.code >= 500
            if not retryable or attempt == retries:
                raise RuntimeError(f"LLM request failed with HTTP {err.code}") from err
        except urllib.error.URLError as err:
            if attempt == retries:
                raise RuntimeError(f"LLM request failed: {err.reason}") from err
        time.sleep(2**attempt)  # exponential backoff: 1s, 2s, ...
    raise RuntimeError("unreachable")
