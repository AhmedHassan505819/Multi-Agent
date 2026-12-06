"""
LESSON 4 - Your first multi-agent system: a pipeline with a feedback loop
========================================================================
Run:  python lessons\04_multi_agent_pipeline.py

THREE agents work together in ONE environment (one graph, one shared state):

    START -> [researcher] -> [writer] -> [reviewer] --approved--> END
                                ^             |
                                `--rejected---'   (max 2 revisions)

  researcher - an AGENT with a tool (search_notes). Gathers facts.
  writer     - a plain LLM call. Turns notes into a short article.
  reviewer   - an LLM with STRUCTURED OUTPUT. Approves or sends feedback.

KEY IDEAS
---------
1. SHARED STATE is how agents communicate. They don't "talk" to each other
   directly - each one reads fields from the state and writes new fields.
   Like coworkers using a shared Google Doc.
2. Each agent gets ONLY what it needs (context engineering). The writer never
   sees the researcher's tool calls - just the clean notes. This keeps a small
   model's context short and focused, which is a huge accuracy win.
3. YOUR CODE controls the flow (deterministic routing). The reviewer outputs
   approved=True/False, and a normal Python `if` decides the next node.
   Start here - it's much more reliable than letting the LLM pick who's next
   (that's lesson 5).
"""

from typing import Literal, TypedDict

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from common import get_llm, search_notes

MAX_REVISIONS = 2
llm = get_llm()


# ---------------------------------------------------------------------------
# 1. SHARED STATE - designed by us this time
# ---------------------------------------------------------------------------
# No reducer here: when a node returns {"draft": "..."}, it REPLACES the old
# value. (Lesson 3's "messages" field APPENDED because of its reducer.)
class TeamState(TypedDict, total=False):
    topic: str            # input from the user
    research_notes: str   # written by researcher
    draft: str            # written by writer
    feedback: str         # written by reviewer
    approved: bool        # written by reviewer
    revisions: int        # how many times the writer has rewritten


# ---------------------------------------------------------------------------
# 2. THE AGENTS
# ---------------------------------------------------------------------------

# --- Researcher: a real tool-using agent ------------------------------------
# create_agent() builds the exact agent graph you wrote by hand in lesson 3
# (agent node + tools node + loop). A compiled graph can be used INSIDE a node
# of another graph - graphs are composable. That's the core of multi-agent.
researcher_agent = create_agent(
    llm,
    tools=[search_notes],
    system_prompt=(
        "You are a researcher. Call search_notes 1-3 times with different keyword "
        "queries about the topic. Then reply with a bullet list of ONLY the facts "
        "you found. Do not invent facts."
    ),
    name="researcher",
)


def researcher_node(state: TeamState) -> dict:
    print("\n[researcher] gathering facts...")
    result = researcher_agent.invoke(
        {"messages": [HumanMessage(f"Research this topic: {state['topic']}")]},
        {"recursion_limit": 10},
    )
    # Show the tool calls the inner agent made (for learning only).
    for msg in result["messages"]:
        for call in getattr(msg, "tool_calls", None) or []:
            print(f"  [researcher] tool: {call['name']}({call['args']})")

    notes = result["messages"][-1].content  # only keep the final summary
    print(f"  [researcher] notes:\n{indent(notes)}")
    return {"research_notes": notes}


# --- Writer: no tools, just an LLM with a clear role -------------------------
# LEARN: not every "agent" needs tools. A focused prompt + the right slice of
# state is often enough. Simpler = more reliable on an 8B model.
def writer_node(state: TeamState) -> dict:
    revisions = state.get("revisions", 0)
    print(f"\n[writer] writing draft (revision {revisions})...")

    prompt = (
        f"Topic: {state['topic']}\n\n"
        f"Research notes:\n{state['research_notes']}\n\n"
        "Write a short article (max 120 words) using ONLY facts from the notes. "
        "Output ONLY the article text - no intro line like 'Here is the article'."
    )
    if state.get("feedback"):  # we are in the feedback loop
        prompt += (
            f"\n\nYour previous draft:\n{state['draft']}\n\n"
            f"Editor feedback you MUST address:\n{state['feedback']}"
        )

    draft = llm.invoke([
        SystemMessage("You are a clear, friendly science writer."),
        HumanMessage(prompt),
    ]).content
    print(indent(draft))
    return {"draft": draft, "revisions": revisions + 1}


# --- Reviewer: structured output = a decision our code can read --------------
class Review(BaseModel):
    approved: bool = Field(description="True if the draft is accurate and clear")
    feedback: str = Field(description="If not approved: specific changes needed. If approved: 'none'")


reviewer_llm = llm.with_structured_output(Review)


def reviewer_node(state: TeamState) -> dict:
    print("\n[reviewer] checking draft...")
    # LEARN (real bug we hit!): the first version asked the LLM to check
    # "is it over 120 words?". It rejected an 85-word draft TWICE for being too
    # long. LLMs see tokens, not words - they can't count reliably.
    # Rule: let CODE do what code is good at (counting, math, dates, lookups)
    # and give the LLM the result. Same reason the math agent in lesson 5 uses tools.
    word_count = len(state["draft"].split())
    review = reviewer_llm.invoke([
        SystemMessage(
            "You are a strict but fair editor. Check the draft against the research notes. "
            "Reject it ONLY if it states facts that contradict or go beyond the notes, or is "
            "unclear. The word count is measured by code and is always correct - trust it."
        ),
        HumanMessage(
            f"Research notes:\n{state['research_notes']}\n\n"
            f"Draft ({word_count} words, limit 120):\n{state['draft']}"
        ),
    ])
    if word_count > 120:  # a hard rule enforced by code, not by the LLM
        review = Review(approved=False, feedback=f"Too long: {word_count} words. Cut it to under 120.")
    print(f"  [reviewer] approved={review.approved}  feedback={review.feedback!r}")
    return {"approved": review.approved, "feedback": review.feedback}


# ---------------------------------------------------------------------------
# 3. ROUTING - plain Python decides what happens next
# ---------------------------------------------------------------------------
def after_review(state: TeamState) -> Literal["writer", "__end__"]:
    if state["approved"]:
        return END
    if state["revisions"] >= MAX_REVISIONS:
        # LEARN: always cap feedback loops. Two agents can disagree forever.
        print("\n[router] max revisions reached - publishing the latest draft anyway.")
        return END
    print("\n[router] rejected -> sending back to writer")
    return "writer"


# ---------------------------------------------------------------------------
# 4. BUILD THE GRAPH
# ---------------------------------------------------------------------------
builder = StateGraph(TeamState)
builder.add_node("researcher", researcher_node)
builder.add_node("writer", writer_node)
builder.add_node("reviewer", reviewer_node)

builder.add_edge(START, "researcher")
builder.add_edge("researcher", "writer")
builder.add_edge("writer", "reviewer")
builder.add_conditional_edges("reviewer", after_review)

graph = builder.compile()


def indent(text: str) -> str:
    return "\n".join("    " + line for line in text.strip().splitlines())


if __name__ == "__main__":
    print(graph.get_graph().draw_mermaid())

    final_state = graph.invoke({"topic": "solar panels", "revisions": 0})

    print("\n" + "=" * 70)
    print(f"FINAL ARTICLE (after {final_state['revisions']} draft(s), approved={final_state['approved']}):")
    print("=" * 70)
    print(final_state["draft"])

    # EXERCISES
    # 1. Change the topic to "electric cars" or "coffee".
    # 2. Make the reviewer stricter ("max 60 words") and watch the loop run.
    # 3. Add a 4th agent: a "translator" node after approval that translates
    #    the article to Urdu. Where do you add the node and which edges change?
    # 4. Run two researchers IN PARALLEL: add edges START->researcher_a and
    #    START->researcher_b, and both -> writer. (Give them different state
    #    fields so they don't overwrite each other!)
