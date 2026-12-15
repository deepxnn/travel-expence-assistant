"""The tool-calling loop from 01_tools.py as a LangGraph graph.

Part A builds the agent -> tools -> agent graph by hand; Part B builds the same agent
with create_agent.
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


# --- Part A: graph built by hand ---------------------------------------------
model_with_tools = model.bind_tools(tools)


def agent(state: MessagesState):
    """Call the model on the full conversation and append its reply."""
    reply = model_with_tools.invoke(state["messages"])
    return {"messages": [reply]}


builder = StateGraph(MessagesState)
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)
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
    for step, chunk in enumerate(
        graph.stream({"messages": [HumanMessage(question)]}, stream_mode="updates"), start=1
    ):
        for node, update in chunk.items():
            print(f"step {step} [{node}] {summarize(node, update)}")


# --- Part B: same agent via create_agent -------------------------------------
print("\n=== PART B: create_agent ===")
shortcut_agent = create_agent(model, tools=tools)
result = shortcut_agent.invoke({"messages": [HumanMessage(Q2)]})
print(result["messages"][-1].text)
