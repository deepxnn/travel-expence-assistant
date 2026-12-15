"""Smoke test: confirm the Gemini model configured in .env responds."""

import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

model = init_chat_model(
    os.environ["GEMINI_MODEL"],
    model_provider="google_genai",
)

reply = model.invoke("In one sentence, what is a travel expense policy?")

print("Type of reply:", type(reply).__name__)
print("Answer:", reply.text)
