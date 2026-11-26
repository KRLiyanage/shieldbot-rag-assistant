"""Run: uv run python -m shieldbot_rag_assistant.check_models
Checks that your key works with the chat + embedding models from .env"""
from .config import CHAT_MODEL, EMBED_MODEL
from .llm import chat, embed

print(f"CHAT_MODEL  = {CHAT_MODEL}")
print(f"EMBED_MODEL = {EMBED_MODEL}\n")

try:
    print("chat  OK ->", repr(chat([{"role": "user", "content": "Reply with the single word: OK"}])))
except Exception as e:
    print("chat  FAIL ->", str(e)[:300])

try:
    v = embed(["waiting period"])
    print("embed OK -> dim", v.shape[1])
except Exception as e:
    print("embed FAIL ->", str(e)[:300])
