"""
LESSON 2 - LangChain building blocks
====================================
Run:  python lessons\02_langchain_basics.py

Lesson 1 did everything by hand. LangChain gives us standard building
blocks so the same code works with ANY model provider (Ollama, Claude,
OpenAI, ...).  Swapping providers = changing ONE line in common.py.

The 4 building blocks you will use in every later lesson:
  A. Chat model   - ChatOllama(...).invoke(messages) -> AIMessage
  B. Messages     - SystemMessage, HumanMessage, AIMessage, ToolMessage
  C. Tools        - @tool turns a function into a tool (schema auto-generated)
  D. Structured output - force the model to reply in a fixed shape (Pydantic)
"""

from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from common import get_llm

llm = get_llm()


def section(title: str) -> None:
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


# ---------------------------------------------------------------------------
# A + B. Chat model and messages
# ---------------------------------------------------------------------------
section("A. A plain model call")

# Same idea as the dicts in lesson 1 ({"role": "user", ...}), but as classes.
messages = [
    SystemMessage("You are a teacher. Answer in ONE sentence."),
    HumanMessage("What is an AI agent?"),
]
reply = llm.invoke(messages)

print("type:   ", type(reply).__name__)  # -> AIMessage
print("content:", reply.content)
# LEARN: the AIMessage also carries metadata, e.g. token usage:
print("tokens: ", reply.usage_metadata)


# ---------------------------------------------------------------------------
# C. Tools
# ---------------------------------------------------------------------------
section("C. Tools with @tool")


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    fake = {"lahore": "34C and sunny", "london": "12C and rainy", "tokyo": "18C and cloudy"}
    return fake.get(city.strip().lower(), f"No weather data for {city}.")


# Compare with the hand-written JSON schema in lesson 1 - LangChain built it
# from the function name, type hints and docstring:
print("name:       ", get_weather.name)
print("description:", get_weather.description)
print("args schema:", get_weather.args)

# bind_tools() = "send these tool schemas along with every request".
llm_with_tools = llm.bind_tools([get_weather])

question = HumanMessage("What's the weather like in Tokyo?")
ai_msg = llm_with_tools.invoke([question])

# The model does NOT run the tool. It returns a *request* to run it:
print("\nmodel's tool_calls:", ai_msg.tool_calls)
# -> [{'name': 'get_weather', 'args': {'city': 'Tokyo'}, 'id': '...', 'type': 'tool_call'}]

if ai_msg.tool_calls:
    # Calling tool.invoke(tool_call) runs the function AND wraps the result
    # in a ToolMessage that carries the matching tool_call_id.
    tool_msg = get_weather.invoke(ai_msg.tool_calls[0])
    print("ToolMessage:       ", repr(tool_msg.content))

    # Send the whole history back: question -> tool request -> tool result
    final = llm_with_tools.invoke([question, ai_msg, tool_msg])
    print("final answer:      ", final.content)
else:
    print("(model answered without the tool:", ai_msg.content, ")")

# LEARN: Look closely - this is EXACTLY lesson 1's loop, just with nicer
# objects. We still had to run the tool and loop ourselves. LangGraph (next
# lesson) automates that loop and adds state, memory and multiple agents.


# ---------------------------------------------------------------------------
# D. Structured output
# ---------------------------------------------------------------------------
section("D. Structured output (very important for multi-agent!)")

# In multi-agent systems, agents often need to make DECISIONS that your code
# reads: "is this draft approved?", "which agent should go next?".
# Parsing free text like "Yeah I think it's mostly fine" is fragile.
# Instead we force the model to return a Pydantic object.


class TicketTriage(BaseModel):
    """How to route a customer support ticket."""
    # LEARN (real bug we hit!): this used to be `category: str` with the
    # description "One of: billing, technical, general". llama3.1 replied
    # "account locked" - not a valid option. A description is only a hint.
    # Literal[...] becomes an `enum` in the JSON schema, and Ollama then
    # CONSTRAINS the output so only these exact values are possible.
    category: Literal["billing", "technical", "general"] = Field(description="Which team handles it")
    urgent: bool = Field(description="True if the customer cannot use the product at all")
    summary: str = Field(description="One-sentence summary of the problem")


triage_llm = llm.with_structured_output(TicketTriage)
ticket = "I was charged twice this month and now my account is locked, I can't log in at all!"
result = triage_llm.invoke(ticket)

print("python type:", type(result).__name__)
print("category:   ", result.category)
print("urgent:     ", result.urgent)
print("summary:    ", result.summary)
# LEARN: result.category is a real Python string you can use in an `if`.
# This is how a "router" or "reviewer" agent controls the flow in lessons 4-5.

# EXERCISES
# 1. Add a second tool (e.g. `add`) to bind_tools and ask a math question.
# 2. Change the TicketTriage categories, or add a field like `language: str`.
# 3. Remove the docstring from get_weather. What happens? (LangChain needs it -
#    the description is how the model knows what the tool is for.)
