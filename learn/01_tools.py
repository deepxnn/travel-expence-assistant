"""Manual tool calling with Gemini: one tool request, one tool result, one final answer."""

import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, ToolMessage
from langchain.tools import tool

load_dotenv()

HOTEL_LIMITS = {"chennai": 4500, "coimbatore": 3500, "bengaluru": 5000}


@tool
def get_hotel_limit(city: str) -> int:
    """Return the company's maximum hotel amount per night, in rupees, for a city.

    Args:
        city: Name of the city the employee is staying in, e.g. "Chennai".
    """
    return HOTEL_LIMITS.get(city.strip().lower(), 3000)


model = init_chat_model(os.environ["GEMINI_MODEL"], model_provider="google_genai")
model_with_tools = model.bind_tools([get_hotel_limit])
tools_by_name = {get_hotel_limit.name: get_hotel_limit}

messages = [
    HumanMessage("My hotel in Chennai costs 5500 per night. Is that within the company limit?")
]

ai_msg = model_with_tools.invoke(messages)
messages.append(ai_msg)

print("=== Round 1: model's tool requests ===")
for call in ai_msg.tool_calls:
    print(f"Tool: {call['name']}  Args: {call['args']}  id: {call['id']}")
    result = tools_by_name[call["name"]].invoke(call["args"])
    print(f"  -> result: {result}")
    messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

final_msg = model_with_tools.invoke(messages)
messages.append(final_msg)

print("\n=== Round 2: final answer ===")
print(final_msg.text)

print("\n=== Full message list ===")
for i, msg in enumerate(messages, start=1):
    kind = type(msg).__name__.replace("Message", "")
    text = msg.text or f"(no text; tool_calls={msg.tool_calls})"
    print(f"{i}. [{kind}] {text}")
