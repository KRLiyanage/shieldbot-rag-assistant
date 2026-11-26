"""ShieldBot - Gradio chat UI  (R11, B1 staff mode, B2 streaming, B5 feedback logging)

Run:  uv run python app.py
"""
import inspect
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))   # works locally and on HF Spaces

import gradio as gr

from shieldbot_rag_assistant.config import LOG_DIR
from shieldbot_rag_assistant.guardrails import HOTLINE
from shieldbot_rag_assistant.pipeline import ask_stream, get_index

STAFF_PASSWORD = os.getenv("STAFF_PASSWORD", "")      # set in .env to protect Staff mode
FEEDBACK_FILE = LOG_DIR / "feedback.jsonl"

CUSTOMER_LABEL = "Customer"
STAFF_LABEL = "Staff (internal documents)"

EXAMPLES = [
    "What is the waiting period for pre-existing conditions under Health Shield Plus?",
    "How much is the comprehensive premium for a private car valued at LKR 8 million?",
    "I am already in Singapore. Can I buy Travel Guard now?",
    "My car was stolen. What should I do and when will I get paid?",
    "What commission do agents earn on life policies?",
    "What is the weather in Colombo today?",
]
SOURCES_EMPTY = "_Sources for the latest answer will appear here._"


# ---------------------------------------------------------------- helpers
def _text(content) -> str:
    """Gradio versions differ: message content can be a str or a list of blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return str(content.get("text", ""))
    if isinstance(content, (list, tuple)):
        return "".join(_text(c) for c in content)
    return str(content or "")


def _clean_history(history) -> list[dict]:
    return [{"role": m["role"], "content": _text(m["content"])}
            for m in (history or []) if isinstance(m, dict) and m.get("role") in ("user", "assistant")]


def _excerpt(text: str, limit: int = 420) -> str:
    """Readable quote of a chunk: keep line breaks (lists/tables), cut on a line boundary,
    drop stray ** so a cut can never leave broken bold markers."""
    lines, size = [], 0
    for line in text.replace("**", "").splitlines():
        if not line.strip():
            continue
        if lines and size + len(line) > limit:
            lines.append("…")
            break
        lines.append(line)
        size += len(line)
    return "\n".join(f"> {l}" for l in lines)


def render_sources(answer) -> str:
    if not answer.sources:
        return "_No document sources for this reply._"
    out = []
    for s in answer.sources:
        lock = " 🔒 internal" if s["audience"] != "public" else ""
        out.append(f"**[{s['n']}] {s['citation']}**{lock}  \n`{s['file']}`\n\n{_excerpt(s['excerpt'])}")
    return "\n\n".join(out)


def _set_last(history: list, text: str) -> list:
    """Replace the assistant's last message and return a fresh copy (safe to yield)."""
    history[-1] = {"role": "assistant", "content": text}
    return list(history)


def log_feedback(entry: dict) -> None:
    LOG_DIR.mkdir(exist_ok=True)
    with FEEDBACK_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _make_chatbot():
    kw = dict(label="ShieldBot", height=520)
    if "type" in inspect.signature(gr.Chatbot.__init__).parameters:   # Gradio 4/5 need this
        kw["type"] = "messages"
    return gr.Chatbot(**kw)


# ---------------------------------------------------------------- handlers
def respond(message, history, mode_label, password, turns):
    message = (message or "").strip()
    history = list(history or [])
    turns = list(turns or [])
    if not message:
        yield list(history), "", SOURCES_EMPTY, turns
        return

    prior = _clean_history(history)                       # memory for query rewriting (R7)
    history += [{"role": "user", "content": message},
                {"role": "assistant", "content": "🔎 Searching our documents…"}]
    yield list(history), "", SOURCES_EMPTY, turns

    mode = "staff" if mode_label == STAFF_LABEL else "customer"
    if mode == "staff" and STAFF_PASSWORD and password != STAFF_PASSWORD:
        yield (_set_last(history, "Staff mode needs the correct staff password. Please check it and try again."),
               "", SOURCES_EMPTY, turns)
        return

    partial, final = "", None
    try:
        for kind, val in ask_stream(message, prior, mode):
            if kind == "token":                           # B2: token streaming
                partial += val
                yield _set_last(history, partial), "", SOURCES_EMPTY, turns
            else:
                final = val
    except Exception as e:                                # never show a stack trace to a customer
        print("ShieldBot error:", repr(e))
        yield (_set_last(history, f"Sorry, something went wrong on our side. Please try again, or call our "
                                  f"hotline on {HOTLINE} (24 hours)."), "", SOURCES_EMPTY, turns)
        return

    shown = final.markdown()
    history = _set_last(history, shown)
    turns.append({"shown": shown, "question": message, "standalone": final.standalone_question,
                  "answer": final.text, "category": final.category, "mode": mode,
                  "refused": final.refused, "sources": [s["citation"] for s in final.sources]})
    yield history, "", render_sources(final), turns


def on_like(data: gr.LikeData, turns):
    """B5: 👍 / 👎 -> logs/feedback.jsonl (question, answer, sources, rating)."""
    shown = _text(data.value).strip()
    match = next((t for t in reversed(turns or []) if t["shown"].strip() == shown), None)
    rating = "up" if data.liked else ("down" if data.liked is False else "cleared")
    entry = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "rating": rating,
             **(match or {"question": None, "answer": shown, "sources": [], "mode": None})}
    entry.pop("shown", None)
    log_feedback(entry)
    gr.Info("Thanks for your feedback!")


def on_mode_change(mode_label):
    staff = mode_label == STAFF_LABEL
    note = ("⚠️ **Staff mode:** internal documents are included. Do not share these answers with customers."
            if staff else "Customer mode: only public, current documents are used.")
    return gr.update(visible=staff and bool(STAFF_PASSWORD)), note


# ---------------------------------------------------------------- UI
def build_app(preload: bool = True) -> gr.Blocks:
    if preload:
        get_index()                                       # build/load the index before the first question

    with gr.Blocks(title="ShieldBot - Ceylon Shield Insurance") as demo:
        gr.Markdown("# 🛡️ ShieldBot\n**Ceylon Shield Insurance** assistant. Answers come only from our "
                    "official documents, with sources.")
        turns = gr.State([])

        with gr.Row():
            with gr.Column(scale=3):
                chatbot = _make_chatbot()
                with gr.Row():
                    msg = gr.Textbox(placeholder="Ask about motor, health, life, home or travel insurance…",
                                     show_label=False, scale=5, autofocus=True)
                    send = gr.Button("Send", variant="primary", scale=1)
                gr.Examples(EXAMPLES, inputs=msg, label="Try these")
            with gr.Column(scale=2):
                mode = gr.Radio([CUSTOMER_LABEL, STAFF_LABEL], value=CUSTOMER_LABEL, label="Mode")
                password = gr.Textbox(label="Staff password", type="password", visible=False)
                mode_note = gr.Markdown("Customer mode: only public, current documents are used.")
                gr.Markdown("### Sources")
                sources = gr.Markdown(SOURCES_EMPTY)
                clear = gr.Button("Clear conversation")
        gr.Markdown(f"_ShieldBot can make mistakes. For claim decisions or urgent help, call **{HOTLINE}** "
                    "(24 hours). It does not give financial advice._")

        io = dict(inputs=[msg, chatbot, mode, password, turns], outputs=[chatbot, msg, sources, turns])
        msg.submit(respond, **io)
        send.click(respond, **io)
        chatbot.like(on_like, [turns], None)
        mode.change(on_mode_change, mode, [password, mode_note])
        clear.click(lambda: ([], "", SOURCES_EMPTY, []), None, [chatbot, msg, sources, turns])
    return demo


if __name__ == "__main__":
    build_app().queue().launch()
