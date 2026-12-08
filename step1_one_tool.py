import json

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()
MODEL = "gpt-4o-mini"


# --------------------------------------------------
# PART 1: the real Python function (the "tool").
# The LLM can NOT run this. It can only ask us to run it.
# --------------------------------------------------

PRICES = {"starter": 15, "team": 79, "enterprise": None}


def get_plan_price(plan):
    price = PRICES.get(plan.lower())

    if plan.lower() not in PRICES:
        return f"Unknown plan '{plan}'. Available plans: {list(PRICES)}"
    if price is None:
        return "Enterprise has custom pricing."
    return f"The {plan} plan costs {price} dollars per month."


# --------------------------------------------------
# PART 2: describe the tool to the LLM.
# This JSON is the ONLY thing the model sees about our function:
# its name, what it does, and what arguments it takes.
# The "description" matters a lot: it is how the model decides
# WHEN to use the tool.
# --------------------------------------------------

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


# --------------------------------------------------
# PART 3: first call. We send the question AND the tool list.
# --------------------------------------------------

messages = [{"role": "user", "content": "How much does the Team plan cost?"}]

first = client.chat.completions.create(
    model=MODEL,
    messages=messages,
    tools=tools,
)

reply = first.choices[0].message

print("1) Did the model answer directly?  ->", reply.content)
print("2) Did it ask to call a tool?      ->", reply.tool_calls)


# --------------------------------------------------
# PART 4: the model did NOT answer. It asked us to call a tool.
# We run the function ourselves and send the result back.
# --------------------------------------------------

if reply.tool_calls:
    tool_call = reply.tool_calls[0]
    print(tool_call)
    name = tool_call.function.name
    arguments = json.loads(tool_call.function.arguments)   # JSON text -> dict
    print(f"\n3) Model wants: {name}({arguments})")

    result = get_plan_price(**arguments)                   # WE run the function
    print(f"4) Our function returned: {result}")

    # Conversation so far: user question, the model's tool request,
    # and the tool's result (matched by tool_call_id).
    messages.append(reply)
    messages.append({
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": result,
    })

    # --------------------------------------------------
    # PART 5: second call. The model now sees the result
    # and writes the final answer.
    # --------------------------------------------------

    second = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=tools,
    )

    print("\n5) Final answer:", second.choices[0].message.content)
