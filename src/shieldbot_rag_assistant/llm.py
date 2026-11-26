"""Thin OpenAI wrapper: embeddings + chat. openai is imported lazily so offline steps work."""
import time

import numpy as np

from .config import CHAT_MODEL, EMBED_MODEL

_client = None


def client():
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI()          # reads OPENAI_API_KEY from .env (loaded in config.py)
    return _client


def _retry(fn, tries: int = 4):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:      # rate limit / transient network error
            if i == tries - 1:
                raise
            time.sleep(2 ** i)


def embed(texts: list[str], batch_size: int = 96) -> np.ndarray:
    """Return L2-normalised embeddings, shape (len(texts), dim)."""
    vecs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        r = _retry(lambda: client().embeddings.create(model=EMBED_MODEL, input=batch))
        vecs.extend(d.embedding for d in r.data)
    arr = np.asarray(vecs, dtype=np.float32)
    return arr / np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12, None)


def chat(messages: list[dict], model: str | None = None, **kwargs) -> str:
    """Single chat completion. NOTE: no temperature / max_tokens on purpose
    (reasoning-family models reject some of them)."""
    r = _retry(lambda: client().chat.completions.create(
        model=model or CHAT_MODEL, messages=messages, **kwargs))
    return r.choices[0].message.content


def chat_stream(messages: list[dict], model: str | None = None, **kwargs):
    """Yield the answer piece by piece (token streaming)."""
    stream = _retry(lambda: client().chat.completions.create(
        model=model or CHAT_MODEL, messages=messages, stream=True, **kwargs))
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def chat_tools(messages: list[dict], tools: list[dict], model: str | None = None) -> dict:
    """One chat call with function calling. Returns {"content": str|None, "tool_calls": [{"id","name","arguments"}]}."""
    r = _retry(lambda: client().chat.completions.create(
        model=model or CHAT_MODEL, messages=messages, tools=tools))
    m = r.choices[0].message
    return {"content": m.content,
            "tool_calls": [{"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments}
                           for tc in (m.tool_calls or [])]}
