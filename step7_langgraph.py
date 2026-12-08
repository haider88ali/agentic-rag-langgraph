"""Step 7: the step 3 agent again, built with LangGraph.

Same model, same tools. Only the loop is different:
instead of a for-loop, we draw a graph.

    START -> model -> wants a tool? -- yes --> tools --> back to model
                                    -- no  --> END
"""
import json
import operator
from typing import Annotated, TypedDict

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph

# Reuse what we already wrote in step 3
from step5_agentic_rag import AVAILABLE_TOOLS, MODEL, client, tools


# STATE: the data that travels through the graph.
# operator.add means "ADD new messages to the list, do not replace it"
class State(TypedDict):
    messages: Annotated[list, operator.add]


# NODE 1: ask the model
def call_model(state):
    print(f"model calling ....")
    reply = client.chat.completions.create(
        model=MODEL,
        messages=state["messages"],
        tools=tools,
        temperature=0,
    ).choices[0].message

    print(f"model saving state ....",reply.model_dump(exclude_none=True))
    # model_dump turns the reply into a normal dictionary
    return {"messages": [reply.model_dump(exclude_none=True)]}


# NODE 2: run the tools the model asked for
def call_tools(state):
    
    results = []
    print(f"tool calling ....")
    for tool_call in state["messages"][-1]["tool_calls"]:
        name = tool_call["function"]["name"]
        arguments = json.loads(tool_call["function"]["arguments"])
        result = AVAILABLE_TOOLS[name](**arguments)
        print(f"   tool: {name}({arguments}) -> {result}")

        results.append({
            "role": "tool",
            "tool_call_id": tool_call["id"],
            "content": result,
        })

    return {"messages": results}


# DECISION: where do we go after the model?
def next_step(state):
    return "tools" if state["messages"][-1].get("tool_calls") else END


# BUILD THE GRAPH
builder = StateGraph(State)
builder.add_node("model", call_model)
builder.add_node("tools", call_tools)
builder.add_edge(START, "model")
builder.add_conditional_edges("model", next_step, ["tools", END])
builder.add_edge("tools", "model")
graph = builder.compile()


def run_agent(question):
    start = {"messages": [
        {"role": "system", "content": "You answer questions about NimbusDB plans. "
                                      "Use the tools for facts and math."},
        {"role": "user", "content": question},
    ]}

    try:
        # recursion_limit does the job of MAX_STEPS
        end = graph.invoke(start, {"recursion_limit": 16})
    except GraphRecursionError:
        return "Stopped: the agent reached the maximum number of steps."

    return end["messages"][-1]["content"]


if __name__ == "__main__":
    while True:
        question = input("\nAsk the agent (or 'exit'): ").strip()

        if question.lower() == "exit":
            break
        if question:
            print("\nAnswer:", run_agent(question))
