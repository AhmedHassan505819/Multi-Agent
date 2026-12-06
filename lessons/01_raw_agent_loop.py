"""
LESSON 1 - An agent with NO framework
=====================================
Run:  python lessons\01_raw_agent_loop.py

Goal: understand what an "agent" REALLY is before any framework hides it.

THE BIG IDEA
------------
An LLM can only produce text. It cannot run code, check the weather, or
search anything. An "agent" is just this loop around the LLM:

    1. Send the conversation + a list of available tools to the model.
    2. The model replies with EITHER
         a) a final answer            -> we are done, or
         b) "please call tool X with arguments Y"  (a *tool call*)
    3. If (b): WE run the Python function ourselves, append the result to
       the conversation as a "tool" message, and go back to step 1.

That's it. LangChain, LangGraph, CrewAI, the OpenAI/Claude agent SDKs...
they are all fancier versions of this ~30 line loop.

Here we talk to Ollama directly with the `ollama` Python package.
"""

import json

import ollama

from common import MODEL_NAME, NUM_CTX


# ---------------------------------------------------------------------------
# STEP 1: The tools are just normal Python functions.
# ---------------------------------------------------------------------------
def get_weather(city: str) -> str:
    fake = {"lahore": "34C and sunny", "london": "12C and rainy", "tokyo": "18C and cloudy"}
    return fake.get(city.strip().lower(), f"No weather data for {city}.")


def add(a: float, b: float) -> float:
    # LEARN: models sometimes send numbers as strings ("17.5").
    # "17.5" + "24.5" in Python would give "17.524.5"!  Always validate /
    # convert tool inputs - never trust the model's arguments blindly.
    return float(a) + float(b)


# A lookup table so we can find the function by the name the model gives us.
TOOLS = {"get_weather": get_weather, "add": add}


# ---------------------------------------------------------------------------
# STEP 2: Describe the tools to the model.
# ---------------------------------------------------------------------------
# The model never sees your Python code. It only sees this description
# (a JSON schema). Its job is to output a tool NAME + ARGUMENTS that match.
# Frameworks generate this for you from type hints + docstrings (lesson 2).
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name, e.g. Lahore"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add",
            "description": "Add two numbers together.",
            "parameters": {
                "type": "object",
                "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                "required": ["a", "b"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# STEP 3: The agent loop.
# ---------------------------------------------------------------------------
def run_agent(user_question: str, max_steps: int = 5) -> str:
    # The conversation is just a list of messages with roles:
    #   system    -> instructions for the model
    #   user      -> the human
    #   assistant -> the model (may contain tool calls)
    #   tool      -> results of tool calls that WE ran
    messages = [
        {"role": "system", "content": "You are a helpful assistant. Use tools when they help. "
                                      "After you have the tool results, give a short final answer."},
        {"role": "user", "content": user_question},
    ]

    # LEARN: max_steps is a safety net. Without it, a confused model can call
    # tools forever (an infinite loop that burns time/money). Every real agent
    # framework has this - LangGraph calls it `recursion_limit`.
    for step in range(1, max_steps + 1):
        print(f"\n--- step {step}: asking the model ---")
        response = ollama.chat(
            model=MODEL_NAME,
            messages=messages,
            tools=TOOL_SCHEMAS,
            options={"temperature": 0, "num_ctx": NUM_CTX},
        )
        msg = response.message
        messages.append(msg)  # the model's reply becomes part of the history

        # Case (a): no tool calls -> the model is giving its final answer.
        if not msg.tool_calls:
            print("model: (final answer)")
            return msg.content

        # Case (b): the model asked for one or more tools. WE execute them.
        for call in msg.tool_calls:
            name = call.function.name
            args = call.function.arguments  # already a dict
            print(f"model wants to call: {name}({json.dumps(args)})")

            fn = TOOLS.get(name)
            try:
                result = fn(**args) if fn else f"Error: unknown tool '{name}'"
            except Exception as e:  # LEARN: send errors BACK to the model so it can fix itself
                result = f"Error running {name}: {e}"
            print(f"  -> tool result: {result}")

            # Feed the result back so the model can use it on the next step.
            messages.append({"role": "tool", "tool_name": name, "content": str(result)})

    return "Stopped: hit max_steps without a final answer."


if __name__ == "__main__":
    question = "What's the weather in Lahore right now, and what is 17.5 plus 24.5?"
    print(f"USER: {question}")
    answer = run_agent(question)
    print(f"\nFINAL ANSWER:\n{answer}")

    # EXERCISES (try them!)
    # 1. Ask something that needs NO tool ("What is the capital of France?").
    #    Watch the loop finish in one step.
    # 2. Ask for the weather in "Paris" (not in our fake data). What does the
    #    model do with the "No weather data" result?
    # 3. Add a new tool `multiply` (function + schema + TOOLS entry) and ask
    #    "what is 6 times 7 plus 10?". This needs TWO steps of tool calls.
