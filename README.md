# Tool-Calling Agent

Learning project: how LLMs call tools, then how to build an agent loop.
Built step by step: first with no framework, then with LangGraph.

| Step | File | Topic |
|---|---|---|
| 1 | `step1_one_tool.py` | One tool, one call |
| 2 | `step2_agent_loop.py` | The agent loop, several tool calls, step limit |
| 3 | `step3_multiple_tools.py` | Choosing between tools, chaining, a safe calculator |
| 5 | `step5_agentic_rag.py` | Agentic RAG: document search as a tool (needs the `rag-chat-app` backend running) |
| 6 | `step6_mcp_server.py`, `step6_mcp_client.py` | Share the document search through MCP |
| 7 | `step7_langgraph.py` | The step 3 agent rebuilt as a LangGraph graph |
| 8 | `step8_langgraph_rag.py` | Agentic RAG as a LangGraph graph (needs the `rag-chat-app` backend running) |
