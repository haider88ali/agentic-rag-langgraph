import ast
import json
import operator

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()
MODEL = "gpt-4o-mini"
MAX_STEPS = 8

PLANS = {
    "starter":    {"price": 15,   "storage": "5 GB",          "users": "2",         "backups": "7 days"},
    "team":       {"price": 79,   "storage": "100 GB",        "users": "20",        "backups": "30 days"},
    "enterprise": {"price": None, "storage": "not specified", "users": "unlimited", "backups": "365 days"},
}


# --------------------------------------------------
# TOOL 1: price lookup
# --------------------------------------------------

def get_plan_price(plan):
    info = PLANS.get(plan.lower())

    if info is None:
        return f"Unknown plan '{plan}'. Available plans: {list(PLANS)}"
    if info["price"] is None:
        return "Enterprise has custom pricing."
    return f"The {plan} plan costs {info['price']} dollars per month."


# --------------------------------------------------
# TOOL 2: feature lookup
# --------------------------------------------------

def get_plan_features(plan):
    info = PLANS.get(plan.lower())

    if info is None:
        return f"Unknown plan '{plan}'. Available plans: {list(PLANS)}"
    return (
        f"{plan}: storage {info['storage']}, users {info['users']}, "
        f"backups kept {info['backups']}."
    )


# --------------------------------------------------
# TOOL 3: a SAFE calculator.
# NEVER use eval() here: the text comes from the model (which can
# be influenced by the user), and eval() runs ANY Python code.
# Instead we parse the text and allow only numbers and + - * /
# --------------------------------------------------

OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
}


def _evaluate(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        return OPERATORS[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
        return OPERATORS[type(node.op)](_evaluate(node.operand))
    raise ValueError("only numbers and + - * / are allowed")


def calculate(expression):
    try:
        if len(expression) > 200:
            raise ValueError("expression is too long")
        result = _evaluate(ast.parse(expression, mode="eval").body)
        return f"{expression} = {result}"
    except (SyntaxError, ValueError, ZeroDivisionError) as error:
        # Return the problem as text, so the model can correct itself
        return f"Could not calculate '{expression}': {error}"


# --------------------------------------------------
# Tool descriptions. The model chooses a tool using ONLY
# these names and descriptions, so make them clear and distinct.
# --------------------------------------------------

def make_tool(name, description, argument, argument_description):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    argument: {"type": "string", "description": argument_description}
                },
                "required": [argument],
            },
        },
    }


tools = [
    make_tool(
        "get_plan_price",
        "Get the monthly price of a NimbusDB plan.",
        "plan", "starter, team or enterprise",
    ),
    make_tool(
        "get_plan_features",
        "Get storage, user limit and backup retention of a NimbusDB plan.",
        "plan", "starter, team or enterprise",
    ),
    make_tool(
        "calculate",
        "Do arithmetic. Use this for EVERY calculation instead of doing math yourself.",
        "expression", "for example: (79 - 15) * 12",
    ),
]

AVAILABLE_TOOLS = {
    "get_plan_price": get_plan_price,
    "get_plan_features": get_plan_features,
    "calculate": calculate,
}


# --------------------------------------------------
# The agent loop (same idea as step 2)
# --------------------------------------------------

def run_tool(tool_call):
    name = tool_call.function.name
    arguments = json.loads(tool_call.function.arguments)
    result = AVAILABLE_TOOLS[name](**arguments)
    print(f"   tool: {name}({arguments}) -> {result}")
    return result


def run_agent(question):
    messages = [
        {"role": "system", "content": "You answer questions about NimbusDB plans. "
                                      "Use the tools for facts and math."},
        {"role": "user", "content": question},
    ]

    for step in range(1, MAX_STEPS + 1):
        print(f"\nStep {step}")
        print(f"\n message {messages}")

        reply = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            temperature=0,
        ).choices[0].message

        if not reply.tool_calls:
            return reply.content

        messages.append(reply)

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
