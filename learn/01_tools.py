"""Step 8: manual tool calling with LangChain v1 + Gemini.

We run the "agent loop" by hand so we can see each step:
model asks for a tool -> we run it -> we send the result back -> model answers.
"""

import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, ToolMessage
from langchain.tools import tool

load_dotenv()


# --- 1. A tool -------------------------------------------------------------
# @tool turns a plain function into something the model can "see".
# The name, type hints and docstring become the tool's schema for the model.
HOTEL_LIMITS = {"chennai": 4500, "coimbatore": 3500, "bengaluru": 5000}


@tool
def get_hotel_limit(city: str) -> int:
    """Return the company's maximum hotel amount per night, in rupees, for a city.

    Args:
        city: Name of the city the employee is staying in, e.g. "Chennai".
    """
    return HOTEL_LIMITS.get(city.strip().lower(), 3000)


# --- 2. Model + tools ------------------------------------------------------
# bind_tools tells the model which tools it may ask for.
# It does NOT run them: running tools is our job in this script.
model = init_chat_model(os.environ["GEMINI_MODEL"], model_provider="google_genai")
model_with_tools = model.bind_tools([get_hotel_limit])

# A lookup so we can find a tool by the name the model asks for.
tools_by_name = {get_hotel_limit.name: get_hotel_limit}


# --- 3. The conversation is just a list of messages ------------------------
messages = [
    HumanMessage("My hotel in Chennai costs 5500 per night. Is that within the company limit?")
]


# --- 4. The agent loop, by hand --------------------------------------------
# Round 1: the model decides it needs a tool. It returns an AIMessage
# whose .tool_calls lists what it wants (name, args, id).
ai_msg = model_with_tools.invoke(messages)
messages.append(ai_msg)

print("=== Round 1: model's tool requests ===")
for call in ai_msg.tool_calls:
    print(f"Tool: {call['name']}  Args: {call['args']}  id: {call['id']}")

    # We run the tool ourselves...
    result = tools_by_name[call["name"]].invoke(call["args"])
    print(f"  -> result: {result}")

    # ...and send the result back. tool_call_id links this answer
    # to the exact request it is answering.
    messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

# Round 2: the model now sees its own request plus our tool result,
# so it can write a final answer.
final_msg = model_with_tools.invoke(messages)
messages.append(final_msg)

print("\n=== Round 2: final answer ===")
print(final_msg.text)


# --- 5. How the conversation grew ------------------------------------------
print("\n=== Full message list ===")
for i, msg in enumerate(messages, start=1):
    kind = type(msg).__name__.replace("Message", "")  # Human / AI / Tool
    text = msg.text or f"(no text; tool_calls={msg.tool_calls})"
    print(f"{i}. [{kind}] {text}")
