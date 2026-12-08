import json

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()
MODEL = "gpt-4o-mini"
MAX_STEPS = 5    # safety limit: never let an agent loop forever


# --------------------------------------------------
# The tool (same as step 1)
# --------------------------------------------------

PRICES = {"starter": 15, "team": 79, "enterprise": None}


def get_plan_price(plan):
    key = plan.lower()

    if key not in PRICES:
        return f"Unknown plan '{plan}'. Available plans: {list(PRICES)}"
    if PRICES[key] is None:
        return "Enterprise has custom pricing."
    return f"The {plan} plan costs {PRICES[key]} dollars per month."


tools = [
    {
        "type": "function",
        "function": {
            "name": "get_plan_price",
            "description": "Get the monthly price of a NimbusDB plan.",
            "parameters": {
                "type": "object",
                "properties": {
                    "plan": {
                        "type": "string",
                        "description": "Plan name: starter, team or enterprise",
                    }
                },
                "required": ["plan"],
            },
        },
    }
]

# Maps the tool NAME (what the model sends) to the Python function
AVAILABLE_TOOLS = {"get_plan_price": get_plan_price}


# --------------------------------------------------
# Run ONE tool call and return the result as text
# --------------------------------------------------

def run_tool(tool_call):
    name = tool_call.function.name
    arguments = json.loads(tool_call.function.arguments)

    result = AVAILABLE_TOOLS[name](**arguments)

    print(f"   tool: {name}({arguments}) -> {result}")
    return result


# --------------------------------------------------
# THE AGENT LOOP
#   ask the model -> if it wants tools, run them all and
#   send the results back -> repeat until it answers in text
# --------------------------------------------------

def run_agent(question):
    messages = [{"role": "user", "content": question}]

    for step in range(1, MAX_STEPS + 1):
        print(f"\nStep {step}: asking the model...")

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
        )
        reply = response.choices[0].message

        # No tool requested: this is the final answer
        if not reply.tool_calls:
            return reply.content

        # Remember what the model asked for
        messages.append(reply)

        # The model may ask for SEVERAL tools at once.
        # Every tool_call needs its own "tool" message back.
        for tool_call in reply.tool_calls:
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": run_tool(tool_call),
            })

    return "Stopped: the agent reached the maximum number of steps."


if __name__ == "__main__":
    while True:
        question = input("\nAsk the agent (or 'exit'): ").strip()

        if question.lower() == "exit":
            break
        if not question:
            continue

        print("\nAnswer:", run_agent(question))
