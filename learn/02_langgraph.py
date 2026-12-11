"""Step 9: let LangGraph run the agent loop for us.

In 01_tools.py we ran the loop by hand (call model -> run tools -> call model).
Here LangGraph runs that same loop: we describe it once as a graph, and it
decides when to call the tools and when to stop.
"""

import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage
from langchain.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()


# --- Tools (hard-coded data for now) ---------------------------------------
HOTEL_LIMITS = {"chennai": 4500, "coimbatore": 3500, "bengaluru": 5000}
FOOD_ALLOWANCES = {"chennai": 1000, "coimbatore": 800, "bengaluru": 1200}


@tool
def get_hotel_limit(city: str) -> int:
    """Return the company's maximum hotel amount per night, in rupees, for a city.

    Args:
        city: Name of the city the employee is staying in, e.g. "Chennai".
    """
    return HOTEL_LIMITS.get(city.strip().lower(), 3000)


@tool
def get_food_allowance(city: str) -> int:
    """Return the company's maximum food allowance per day, in rupees, for a city.

    Args:
        city: Name of the city the employee is staying in, e.g. "Chennai".
    """
    return FOOD_ALLOWANCES.get(city.strip().lower(), 700)


tools = [get_hotel_limit, get_food_allowance]
model = init_chat_model(os.environ["GEMINI_MODEL"], model_provider="google_genai")

Q1 = "What's the capital of France?"
Q2 = (
    "I'm in Chennai for 3 nights. My hotel is ₹5,500 per night and I spend ₹900 per day "
    "on food for 3 days. Which of these are within the company limits?"
)


# ===========================================================================
# PART A: build the graph by hand
# ---------------------------------------------------------------------------
# STATE: the data passed between nodes. MessagesState is just
#   {"messages": [...]}, and new messages a node returns are APPENDED, not replaced.
# NODE: a step that reads the state and returns an update. Here:
#   "agent" calls the model, "tools" runs whatever tools the model asked for.
# EDGE: a fixed "go here next" arrow.
# CONDITIONAL EDGE: picks the next node at run time. tools_condition checks
#   the last message: tool calls -> "tools", otherwise -> END. This is the
#   "stop when there are no tool calls" check our manual loop was missing.
# tools -> agent is the arrow that makes it a LOOP.
# COMPILE: checks the graph and turns it into something we can invoke/stream.
# ===========================================================================
model_with_tools = model.bind_tools(tools)


def agent(state: MessagesState):
    """Node: send the whole conversation to the model, append its reply."""
    reply = model_with_tools.invoke(state["messages"])
    return {"messages": [reply]}


builder = StateGraph(MessagesState)
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(tools))  # runs tool calls, returns ToolMessages

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)  # -> "tools" or END
builder.add_edge("tools", "agent")

graph = builder.compile()

print("=== PART A: graph (Mermaid) ===")
print(graph.get_graph().draw_mermaid())


def summarize(node: str, update: dict) -> str:
    """One short line describing what a node added to the state."""
    lines = []
    for msg in update["messages"]:
        if getattr(msg, "tool_calls", None):
            calls = ", ".join(f"{c['name']}({c['args']})" for c in msg.tool_calls)
            lines.append(f"requested tools: {calls}")
        elif msg.type == "tool":
            lines.append(f"tool result: {msg.name} -> {msg.text}")
        else:
            lines.append(f"final answer: {msg.text}")
    return "\n           ".join(lines)


for i, question in enumerate([Q1, Q2], start=1):
    print(f"\n--- Q{i}: {question}")
    # stream_mode="updates" yields {node_name: update} after each node runs.
    for step, chunk in enumerate(
        graph.stream({"messages": [HumanMessage(question)]}, stream_mode="updates"), start=1
    ):
        for node, update in chunk.items():
            print(f"step {step} [{node}] {summarize(node, update)}")


# ===========================================================================
# PART B: the shortcut
# ---------------------------------------------------------------------------
# create_agent builds this same agent -> tools -> agent graph for us
# (plus extras like system prompts and middleware). Same loop, one line.
# ===========================================================================
print("\n=== PART B: create_agent ===")
shortcut_agent = create_agent(model, tools=tools)
result = shortcut_agent.invoke({"messages": [HumanMessage(Q2)]})
print(result["messages"][-1].text)
