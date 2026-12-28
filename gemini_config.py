"""Google's OpenAI-compatible Gemini API endpoint."""
import os
from dotenv import load_dotenv

load_dotenv()
BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
CHAT_MODEL = "gemini-3.1-flash-lite"
EMBED_MODEL = "gemini-embedding-2"


def get_api_key():
    return os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("Gemini_API_Key", "").strip()
