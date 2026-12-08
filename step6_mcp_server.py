"""
An MCP server that shares your PDF search with any MCP-capable app.

    MCP app  --MCP-->  this server  --HTTP-->  rag-chat-app backend
"""
import os

import requests
from mcp.server import MCPServer          # mcp 2.x (older tutorials use FastMCP)

RAG_API_URL = os.getenv("RAG_API_URL", "http://localhost:8000")

mcp = MCPServer("pdf-search")


# --------------------------------------------------
# Each @mcp.tool() function becomes a tool.
# Compare with step 5: there we wrote a JSON schema by hand.
# Here MCP builds it for us from:
#   - the function name      -> tool name
#   - the docstring          -> tool description
#   - the type hints         -> arguments
# --------------------------------------------------

@mcp.tool()
def list_documents() -> list[str]:
    """List the names of the PDF documents that can be searched."""
    response = requests.get(f"{RAG_API_URL}/documents", timeout=30)
    response.raise_for_status()
    return response.json()["documents"]


@mcp.tool()
def search_documents(query: str, source: str | None = None) -> str:
    """Search the uploaded PDFs and return the most relevant passages with page numbers.

    Args:
        query: What to search for. One topic at a time works best.
        source: Optional exact document name, to search only that PDF.
    """
    response = requests.post(
        f"{RAG_API_URL}/search",
        json={"question": query, "source": source, "top_k": 4},
        timeout=60,
    )
    response.raise_for_status()
    results = response.json()["results"]

    if not results:
        return "No results found."

    return "\n\n".join(
        f"({r['source']}, page {r['page']})\n{r['text']}" for r in results
    )


if __name__ == "__main__":
    # "stdio": the MCP app starts this script and talks to it through
    # standard input/output. So NEVER print() in this file: printed text
    # would be mixed into the protocol messages and break the connection.
    mcp.run(transport="stdio")
