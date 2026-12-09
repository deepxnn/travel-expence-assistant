import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

# 1. Open the secret drawer: read .env into memory
load_dotenv()

# 2. Build the "phone line" to Gemini
model = init_chat_model(
    os.environ["GEMINI_MODEL"],
    model_provider="google_genai",
)

# 3. Ask one question
reply = model.invoke("In one sentence, what is a travel expense policy?")

# 4. Print what came back
print("Type of reply:", type(reply).__name__)
print("Answer:", reply.text)