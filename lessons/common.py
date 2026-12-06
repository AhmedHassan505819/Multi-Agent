"""
common.py - shared settings + a shared "toolbox" used by lessons 3, 4 and 5.

Lessons 1 and 2 deliberately define their own tools inline so you can see
exactly how tools work. From lesson 3 on we import them from here so the
lesson files can focus on the NEW concept (graphs, multi-agent, supervisor).
"""

import os

from langchain_core.tools import tool
from langchain_ollama import ChatOllama

# ---------------------------------------------------------------------------
# 1. MODEL SETTINGS  (the ONLY place you change the model)
# ---------------------------------------------------------------------------
# Want to try another model?  Either edit this line, or run:
#     $env:MODEL = "qwen3:8b"; python lessons\03_langgraph_single_agent.py
MODEL_NAME = os.getenv("MODEL", "llama3.1:8b")

# num_ctx = context window in tokens (how much text the model can "see").
# Multi-agent chats grow fast. If this is too small Ollama silently drops
# the OLDEST messages, and the agent "forgets" the task.
# 8192 fits comfortably in a 6 GB RTX 3050 with an 8B model.
NUM_CTX = int(os.getenv("NUM_CTX", "8192"))


def get_llm(temperature: float = 0.0) -> ChatOllama:
    """Return a LangChain chat model that talks to your local Ollama server.

    temperature=0 -> the model picks the most likely token each time.
    That makes tool calls far more consistent, which matters a LOT for
    small models.  Raise it only for creative writing.
    """
    return ChatOllama(model=MODEL_NAME, temperature=temperature, num_ctx=NUM_CTX)


# ---------------------------------------------------------------------------
# 2. A tiny offline "knowledge base"
# ---------------------------------------------------------------------------
# Real systems would use web search or a vector database here. We use a
# hard-coded list so everything runs offline and results are predictable.
KNOWLEDGE_BASE = [
    "The Eiffel Tower in Paris is 330 meters tall.",
    "The Burj Khalifa in Dubai is 828 meters tall, the tallest building in the world.",
    "The Minar-e-Pakistan in Lahore is about 62 meters tall.",
    "Solar panels convert sunlight into electricity using photovoltaic cells.",
    "Modern residential solar panels are typically 20 to 23 percent efficient.",
    "Solar panel prices fell by roughly 90 percent between 2010 and 2023.",
    "Solar panels usually last 25 to 30 years before output drops noticeably.",
    "Electric cars use a battery pack and electric motors instead of a petrol engine.",
    "Electric cars have far fewer moving parts, so maintenance costs are usually lower.",
    "Charging an electric car at home overnight is typically cheaper than buying petrol.",
    "Coffee contains caffeine, a stimulant that blocks adenosine receptors in the brain.",
    "Coffee originated in Ethiopia and spread through Yemen in the 15th century.",
]

_STOPWORDS = {"the", "a", "an", "is", "are", "of", "in", "to", "and", "what", "how",
              "about", "for", "on", "do", "does", "tall", "much", "many"}


def _keywords(text: str) -> set[str]:
    words = {w.strip(".,?!:;'\"()").lower() for w in text.split()}
    return {w for w in words if w and w not in _STOPWORDS}


# ---------------------------------------------------------------------------
# 3. SHARED TOOLS
# ---------------------------------------------------------------------------
# The @tool decorator turns a normal Python function into a LangChain Tool.
#   - the function NAME becomes the tool name
#   - the TYPE HINTS become the JSON schema of the arguments
#   - the DOCSTRING becomes the description the model reads
# The docstring is a prompt! Small models choose tools based on it, so
# write it clearly: what the tool does and WHEN to use it.

@tool
def search_notes(query: str) -> str:
    # LEARN (real bug we hit!): this docstring used to say
    #   "e.g. 'Eiffel Tower height'".
    # In a fresh conversation, "multiply that height by 3" made the model
    # search for... 'Eiffel Tower height' - it copied the example from the
    # tool description! Examples in prompts are powerful; small models copy them.
    """Search the knowledge base for facts. Use this for ANY factual question.
    Pass a short keyword query made from the user's own words."""
    q = _keywords(query)
    scored = [(len(q & _keywords(note)), note) for note in KNOWLEDGE_BASE]
    hits = [note for score, note in sorted(scored, reverse=True) if score > 0][:4]
    return "\n".join(hits) if hits else "No notes found for that query."


@tool
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return float(a) + float(b)


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return float(a) * float(b)


@tool
def divide(a: float, b: float) -> float:
    """Divide a by b."""
    return float(a) / float(b)


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    fake = {"lahore": "34C and sunny", "london": "12C and rainy", "tokyo": "18C and cloudy"}
    return fake.get(city.strip().lower(), f"No weather data for {city}.")
