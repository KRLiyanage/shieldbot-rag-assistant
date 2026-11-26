"""Step 8 / R7 - Query rewriting with chat memory.

"What about the Platinum plan?" is meaningless to a search engine. We turn follow-ups
into standalone questions using the last few turns of the conversation before retrieval.
"""
from typing import Callable

PROMPT = """Rewrite the user's LAST message as a single standalone question that can be understood without the conversation.

Rules:
- Resolve pronouns and short follow-ups ("what about Platinum?", "and for a motorcycle?", "how long does it take?") using the conversation.
- Keep every product, plan, age, amount and other detail that is still relevant.
- Do NOT answer the question. Do NOT add new facts.
- If the last message is already standalone, return it unchanged.
- Output ONLY the rewritten question, nothing else.

Conversation:
{history}

Last message: {question}

Standalone question:"""


def _format_history(history: list[dict], max_turns: int) -> str:
    lines = []
    for m in history[-2 * max_turns:]:
        who = "Customer" if m["role"] == "user" else "Assistant"
        lines.append(f"{who}: {str(m['content'])[:400]}")
    return "\n".join(lines)


def rewrite_query(question: str, history: list[dict] | None,
                  chat_fn: Callable | None = None, max_turns: int = 3) -> str:
    """history = [{"role": "user"|"assistant", "content": "..."}, ...] (Gradio/OpenAI format)."""
    if not history:
        return question                           # first question: nothing to resolve, no LLM call
    if chat_fn is None:
        from .llm import chat as chat_fn
    try:
        out = chat_fn([{"role": "user", "content": PROMPT.format(
            history=_format_history(history, max_turns), question=question)}])
    except Exception:
        return question
    out = (out or "").strip().strip('"').strip("'").strip()
    return out or question


if __name__ == "__main__":                        # python -m shieldbot_rag_assistant.rewrite
    h = [{"role": "user", "content": "What is the annual premium for the Gold health plan if I am 35?"},
         {"role": "assistant", "content": "The Gold plan costs LKR 55,000 per year for ages 31-40."}]
    for q in ["What about the Platinum plan?", "Is the Jaffna branch open on Saturday?"]:
        print(f"{q!r}\n   -> {rewrite_query(q, h)!r}")
