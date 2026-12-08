"""
A tiny MCP client to test the server. No LLM here: it only shows
what any MCP app does behind the scenes.
"""
import asyncio
import os
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters

SERVER = StdioServerParameters(
    command=sys.executable,                                   # this venv's Python
    args=[str(Path(__file__).with_name("step6_mcp_server.py"))],
    env={"RAG_API_URL": os.getenv("RAG_API_URL", "http://localhost:8000")},
)


async def main():
    query = " ".join(sys.argv[1:]) or "title tags"

    # Starts the server as a subprocess and connects to it
    async with Client(SERVER) as client:

        # 1. Discover: "what tools do you have?"
        print("TOOLS")
        for tool in (await client.list_tools()).tools:
            print(f"- {tool.name}: {tool.description.splitlines()[0]}")
            print(f"  arguments: {list(tool.input_schema.get('properties', {}))}")

        # 2. Call a tool
        print(f"\nSEARCH: {query}")
        result = await client.call_tool("search_documents", {"query": query})

        if result.is_error:
            print("The tool returned an error:")
        print(result.content[0].text[:800])


if __name__ == "__main__":
    asyncio.run(main())
