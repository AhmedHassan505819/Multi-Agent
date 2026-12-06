"""
LESSON 5 - The supervisor pattern: an agent that manages other agents
====================================================================
Run:  python lessons\05_supervisor.py

In lesson 4, YOUR CODE decided the order (research -> write -> review).
Here, an LLM "supervisor" decides at runtime which specialist to use,
in what order, and how many times.

                         +-------------------+
          user  ---->    |    SUPERVISOR     |  (an agent whose "tools"
                         +-------------------+   are other agents)
                          /                 \
              ask_researcher(q)        ask_math_expert(q)
                        |                      |
              +------------------+    +------------------+
              | RESEARCH AGENT   |    |   MATH AGENT     |
              | tool: search_notes|   | tools: add,      |
              +------------------+    | multiply, divide |
                                      +------------------+

HOW IT WORKS: "subagents as tools"
----------------------------------
We wrap each specialist agent inside a normal @tool function. To the
supervisor, "ask the math expert" looks exactly like any other tool call.
This is the CURRENT recommended way to build supervisors in LangChain 1.x
(the old `langgraph-supervisor` package is no longer maintained).

WHY SPECIALISTS? Each subagent has a SMALL toolset and a SHORT, focused
prompt, and it starts with a clean context (it never sees the supervisor's
long history). Small models do much better with narrow jobs.

TRADE-OFF vs lesson 4: more flexible, but the LLM can make bad routing
decisions. Watch the output - with an 8B model you may see it skip a step
or call the wrong specialist. That is normal, and exactly what you're here
to learn about.
"""

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from common import add, divide, get_llm, multiply, search_notes

llm = get_llm()

# ---------------------------------------------------------------------------
# 1. The specialists (each one is a full agent: model + tools + loop)
# ---------------------------------------------------------------------------
research_agent = create_agent(
    llm,
    tools=[search_notes],
    system_prompt=(
        "You are a research specialist. Use search_notes to find facts. "
        "Reply with only the facts you found, including exact numbers."
    ),
    name="research_agent",
)

math_agent = create_agent(
    llm,
    tools=[add, multiply, divide],
    system_prompt=(
        "You are a math specialist. ALWAYS use your tools to calculate - never do "
        "math in your head. Reply with the final number and a one-line explanation."
    ),
    name="math_agent",
)


def run_subagent(agent, name: str, question: str) -> str:
    """Run a subagent on a question and return only its final answer."""
    print(f"\n    >>> supervisor -> {name}: {question!r}")
    result = agent.invoke({"messages": [HumanMessage(question)]}, {"recursion_limit": 10})
    for msg in result["messages"]:
        for call in getattr(msg, "tool_calls", None) or []:
            print(f"        [{name}] tool: {call['name']}({call['args']})")
    answer = result["messages"][-1].content
    print(f"    <<< {name} replied: {answer!r}")
    # LEARN: we return ONLY the final answer, not the subagent's whole
    # conversation. That keeps the supervisor's context small and clean.
    return answer


# ---------------------------------------------------------------------------
# 2. Wrap each specialist as a TOOL for the supervisor
# ---------------------------------------------------------------------------
# The docstring is how the supervisor decides WHO to call. Be explicit.
@tool
def ask_researcher(question: str) -> str:
    """Ask the research specialist to look up FACTS (heights, dates, prices, etc.)
    in the knowledge base. Ask one clear, self-contained question."""
    return run_subagent(research_agent, "researcher", question)


@tool
def ask_math_expert(question: str) -> str:
    """Ask the math specialist to do a CALCULATION. Include all the actual
    numbers in the question, e.g. 'What is 828 divided by 330?'."""
    return run_subagent(math_agent, "math_expert", question)


# ---------------------------------------------------------------------------
# 3. The supervisor
# ---------------------------------------------------------------------------
supervisor = create_agent(
    llm,
    tools=[ask_researcher, ask_math_expert],
    # LEARN (real bug we hit!): with a shorter prompt, llama3.1:8b called
    # ask_math_expert({'x': '828', 'y': '330'}) - it INVENTED argument names -
    # then gave up and wrote the tool call as plain text in its answer.
    # Spelling out the exact argument name + an example fixed most cases.
    # Small models need very explicit instructions; big models need far less.
    system_prompt=(
        "You are a supervisor managing two specialists. You cannot look up facts "
        "or do math yourself - you MUST delegate.\n"
        "- For facts, call ask_researcher.\n"
        "- For any calculation, call ask_math_expert.\n"
        "Both tools take exactly ONE argument named `question`, which is a full "
        "sentence. Example: ask_math_expert(question='What is 828 divided by 330?')\n"
        "Work step by step: get the facts FIRST, then call ask_math_expert with "
        "those numbers. Give the final answer only after you have the results."
    ),
    checkpointer=InMemorySaver(),  # so we can ask follow-up questions
    name="supervisor",
)


def ask(question: str, thread_id: str = "team-1") -> None:
    print("\n" + "=" * 70 + f"\nUSER: {question}\n" + "=" * 70)
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 15}
    for update in supervisor.stream({"messages": [HumanMessage(question)]}, config, stream_mode="updates"):
        for node_name, node_update in update.items():
            for msg in (node_update or {}).get("messages", []):
                if getattr(msg, "tool_calls", None):
                    for c in msg.tool_calls:
                        print(f"[supervisor] decides: {c['name']}({c['args']})")
                elif msg.type == "tool" and getattr(msg, "status", "") == "error":
                    # LEARN: when the model sends bad arguments, the tool node does
                    # NOT crash - it sends the error back so the model can retry.
                    print(f"[tools] ERROR sent back to supervisor: {msg.content[:200]}")
                elif msg.type == "ai" and msg.content:
                    print(f"\n[supervisor] FINAL ANSWER: {msg.content}")


if __name__ == "__main__":
    # Needs BOTH specialists, in the right order: research first, then math.
    ask("How many times taller is the Burj Khalifa than the Eiffel Tower?")

    # A follow-up in the same thread - the supervisor remembers the context.
    ask("And what is the combined height of both of them?")

    # EXERCISES
    # 1. Ask something that needs only ONE specialist. Does the supervisor
    #    correctly skip the other one?
    # 2. Add a third specialist, e.g. a "weather_agent" with get_weather, and
    #    ask: "Is it warmer in Lahore or London, and by how many degrees?"
    # 3. Try `$env:MODEL="qwen3:8b"` (after `ollama pull qwen3:8b`) and compare
    #    how well each model routes between specialists.
    # 4. Compare with lesson 4: which tasks suit a fixed pipeline, and which
    #    need a supervisor that decides dynamically?
