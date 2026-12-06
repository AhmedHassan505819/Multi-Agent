"""
LESSON 3 - LangGraph: one agent as a graph
==========================================
Run:  python lessons\03_langgraph_single_agent.py

LangGraph models your app as a GRAPH:

  STATE  - a shared dict that flows through the graph (here: the message list)
  NODES  - Python functions. Each one reads the state and returns an UPDATE
  EDGES  - arrows saying which node runs next. Edges can be CONDITIONAL
           ("if the model asked for a tool go to 'tools', else stop").

We rebuild lesson 1's agent loop as a graph:

        START --> [agent] --(tool calls?)--> [tools]
                     ^   \                      |
                     |    `--(no)--> END        |
                     `--------------------------'

Why bother? Because once your agent is a graph, adding MORE agents is just
adding more nodes and edges (lesson 4). You also get memory, streaming,
step limits and pause/resume for free.
"""

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from common import add, get_llm, get_weather, multiply, search_notes

tools = [get_weather, add, multiply, search_notes]
llm_with_tools = get_llm().bind_tools(tools)

SYSTEM_PROMPT = SystemMessage(
    "You are a helpful assistant. Use tools when you need facts or math. "
    "Use search_notes for factual questions. Keep final answers short."
)
# LEARN (real bugs we hit - prompt engineering is iterative!):
#  v1 (this prompt) + a tool docstring containing the example 'Eiffel Tower
#     height' -> in an EMPTY conversation (chat-2) the model searched for the
#     Eiffel Tower anyway. Root cause = the docstring example, see common.py.
#  v2 added "if 'that' isn't in the conversation, ask the user" -> now it
#     asked EVEN in chat-1, where the Eiffel Tower was right there. Over-correction.
#  v3 added a longer "look at earlier messages first..." rule -> the 8B model
#     started "thinking out loud" and wrote the tool call as TEXT instead of
#     calling it. Long instructions can make small models worse.
#  Final fix: keep the prompt SHORT, and fix the real root cause (the docstring).
#  Lesson: change one thing, re-run, and check ALL cases - not just the broken one.


# ---------------------------------------------------------------------------
# 1. STATE
# ---------------------------------------------------------------------------
# MessagesState is a ready-made state:  {"messages": [ ...list of messages... ]}
# IMPORTANT: it uses a *reducer*. When a node returns {"messages": [new_msg]},
# LangGraph APPENDS new_msg to the list instead of replacing the list.
# (In lesson 4 we design our own state with fields that DO get replaced.)


# ---------------------------------------------------------------------------
# 2. NODES
# ---------------------------------------------------------------------------
def agent_node(state: MessagesState) -> dict:
    """Call the model with the full history. Returns ONLY the new message."""
    response = llm_with_tools.invoke([SYSTEM_PROMPT] + state["messages"])
    return {"messages": [response]}  # appended thanks to the reducer


# ToolNode is a prebuilt node that does what our for-loop did in lesson 1:
# reads the tool_calls from the last AIMessage, runs each tool, and returns
# ToolMessages (errors included, so the model can recover).
tool_node = ToolNode(tools)


# ---------------------------------------------------------------------------
# 3. GRAPH = nodes + edges
# ---------------------------------------------------------------------------
builder = StateGraph(MessagesState)
builder.add_node("agent", agent_node)
builder.add_node("tools", tool_node)

builder.add_edge(START, "agent")
# tools_condition is a tiny prebuilt router:
#   last message has tool_calls -> go to "tools", otherwise -> END
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")  # after tools run, back to the model

# ---------------------------------------------------------------------------
# 4. MEMORY (checkpointer)
# ---------------------------------------------------------------------------
# A checkpointer saves the state after every node, keyed by `thread_id`.
# Same thread_id = same conversation = the agent remembers earlier turns.
# InMemorySaver forgets everything when the script ends. In a real app you'd
# use SqliteSaver / PostgresSaver so conversations survive restarts.
graph = builder.compile(checkpointer=InMemorySaver())


def ask(question: str, thread_id: str) -> None:
    print(f"\nUSER ({thread_id}): {question}")
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 12,  # max node executions - stops infinite loops (lesson 1's max_steps)
    }
    # stream_mode="updates" yields {node_name: update} after EACH node runs,
    # so we can watch the graph execute step by step.
    for update in graph.stream({"messages": [HumanMessage(question)]}, config, stream_mode="updates"):
        for node_name, node_update in update.items():
            for msg in node_update["messages"]:
                if getattr(msg, "tool_calls", None):
                    calls = ", ".join(f"{c['name']}({c['args']})" for c in msg.tool_calls)
                    print(f"  [{node_name}] wants tools: {calls}")
                elif msg.type == "tool":
                    print(f"  [{node_name}] {msg.name} -> {msg.content!r}")
                else:
                    print(f"  [{node_name}] ANSWER: {msg.content}")


if __name__ == "__main__":
    # Print the graph in Mermaid format. Paste it into https://mermaid.live to see it.
    print("Graph (paste into https://mermaid.live):")
    print(graph.get_graph().draw_mermaid())

    ask("How tall is the Eiffel Tower?", thread_id="chat-1")

    # Same thread -> the agent remembers we were talking about the Eiffel Tower.
    ask("Multiply that height by 3.", thread_id="chat-1")

    # Different thread -> fresh memory. "that height" now means nothing.
    ask("Multiply that height by 3.", thread_id="chat-2")

    # LEARN: you can inspect the saved state of any thread:
    saved = graph.get_state({"configurable": {"thread_id": "chat-1"}})
    print(f"\nThread chat-1 has {len(saved.values['messages'])} messages saved in memory.")

    # EXERCISES
    # 1. Set recursion_limit to 2 and run again. What error do you get, and why?
    # 2. Write your own router instead of tools_condition:
    #       def my_router(state): return "tools" if state["messages"][-1].tool_calls else END
    # 3. Note: LangChain's `create_agent(model, tools, system_prompt=...)` builds
    #    THIS EXACT graph for you in one line. We built it by hand to learn.
    #    We'll use create_agent as a shortcut in lessons 4 and 5.
