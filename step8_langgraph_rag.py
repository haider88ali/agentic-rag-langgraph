"""Step 8: agentic RAG with LangGraph.

The graph is the SAME as step 7. Only the tools and the instructions
are different: they now come from step 5 (search your PDFs).

Needs the rag-chat-app backend running.
"""
import operator
from types import SimpleNamespace
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

# RAG tools, instructions and error handling from step 5
from step5_agentic_rag import MAX_STEPS, MODEL, SYSTEM_PROMPT, client, run_tool, tools


class State(TypedDict):
    messages: Annotated[list, operator.add]


# NODE 1: ask the model
def call_model(state):
    # How many times has the model been called, counting this one?
    turn = 1 + sum(m["role"] == "assistant" for m in state["messages"])

    reply = client.chat.completions.create(
        model=MODEL,
        messages=state["messages"],
        tools=tools,
        # On the last turn, no more tools: answer with what you have
        tool_choice="none" if turn >= MAX_STEPS else "auto",
        temperature=0,
    ).choices[0].message

    return {"messages": [reply.model_dump(exclude_none=True)]}


# NODE 2: search the documents (or calculate)
def call_tools(state):
    results = []

    for tool_call in state["messages"][-1]["tool_calls"]:
        # step 5's run_tool expects tool_call.function.name, not a dictionary
        call = SimpleNamespace(function=SimpleNamespace(**tool_call["function"]))

        results.append({
            "role": "tool",
            "tool_call_id": tool_call["id"],
            "content": run_tool(call),
        })

    return {"messages": results}


def next_step(state):
    return "tools" if state["messages"][-1].get("tool_calls") else END


builder = StateGraph(State)
builder.add_node("model", call_model)
builder.add_node("tools", call_tools)
builder.add_edge(START, "model")
builder.add_conditional_edges("model", next_step, ["tools", END])
builder.add_edge("tools", "model")
graph = builder.compile()


def run_agent(question):
    start = {"messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]}

    end = graph.invoke(start, {"recursion_limit": 2 * MAX_STEPS})
    return end["messages"][-1]["content"]


if __name__ == "__main__":
    while True:
        question = input("\nAsk your documents (or 'exit'): ").strip()

        if question.lower() == "exit":
            break
        if question:
            print("\nAnswer:", run_agent(question))
