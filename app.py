"""ShieldBot - Gradio chat UI  (R11, B1 staff mode, B2 streaming, B5 feedback logging)

Run:  uv run python app.py
"""
import hmac
import inspect
import json
import os
import sys
import time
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
SOURCES_EMPTY = "_Sources for the latest answer appear here._"
WELCOME = ("### 👋 Hi, I'm ShieldBot\nAsk me about Ceylon Shield **motor, health, life, home or travel** insurance, "
           "claims, branches or payments. I answer only from our official documents and show my sources.")

CSS = """
.gradio-container { max-width: 1480px !important; margin: 0 auto !important; }
footer { display: none !important; }
#hero { background: linear-gradient(120deg, #0a2f6b 0%, #1259c3 60%, #2f8bf0 100%); border-radius: 16px;
        padding: 9px 22px; margin-bottom: 2px; display: flex; align-items: center; gap: 14px;
        box-shadow: 0 6px 18px rgba(18, 89, 195, .28); }
#hero .logo { font-size: 1.9rem; line-height: 1; }
#hero .title { color: #fff; font-size: 1.4rem; font-weight: 700; letter-spacing: .2px; }
#hero .sub { color: #d6e6ff; font-size: .88rem; margin-top: 1px; }
.pill { border-radius: 12px; padding: 10px 14px; font-weight: 600; font-size: .92rem; border: 1px solid; }
.pill-customer { background: #e8f6ee; color: #14532d; border-color: #a7e0bd; }
.pill-locked   { background: #fff4d6; color: #7a4b00; border-color: #f3d27a; }
.pill-staff    { background: #fde8e8; color: #7f1d1d; border-color: #f2a8a8; }
#sources { max-height: calc(100vh - 600px); min-height: 90px; overflow-y: auto; padding-right: 6px; }
#sources blockquote { margin: 6px 0 0 0; padding: 4px 10px; border-left: 3px solid #1259c3; }
#unlock_status p { margin: 2px 0; font-weight: 600; }
#send { min-width: 90px; }
"""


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


def banner(state: str) -> str:
    """Colour-coded mode indicator shown above the mode switch."""
    if state == "customer":
        return '<div class="pill pill-customer">🟢 Customer mode: public, current documents only</div>'
    if state == "locked":
        return ('<div class="pill pill-locked">🔒 Staff mode is locked: enter the password. '
                'Until then answers use Customer mode.</div>')
    if state == "staff_open":
        return ('<div class="pill pill-staff">🛡️ STAFF MODE: internal documents included '
                '<br><small>(no STAFF_PASSWORD is set, so staff mode is open: demo only)</small></div>')
    return '<div class="pill pill-staff">🛡️ STAFF MODE active: internal documents included</div>'


HERO = ('<div id="hero"><div class="logo">🛡️</div><div><div class="title">ShieldBot</div>'
        '<div class="sub">Ceylon Shield Insurance assistant · answers only from official documents, with sources</div>'
        '</div></div>')


def _check_password(pw: str) -> bool:
    return bool(STAFF_PASSWORD) and hmac.compare_digest((pw or "").encode(), STAFF_PASSWORD.encode())


# ---------------------------------------------------------------- handlers
def respond(message, history, staff_ok, turns):
    message = (message or "").strip()
    history = list(history or [])
    turns = list(turns or [])
    if not message:
        yield history, "", SOURCES_EMPTY, turns
        return

    prior = _clean_history(history)                       # memory for query rewriting (R7)
    history += [{"role": "user", "content": message},
                {"role": "assistant", "content": "🔎 Searching our documents…"}]
    yield list(history), "", SOURCES_EMPTY, turns

    mode = "staff" if staff_ok else "customer"            # staff_ok is set only by the server (on_unlock)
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
    """B5: thumbs up / down -> logs/feedback.jsonl (question, answer, sources, rating)."""
    shown = _text(data.value).strip()
    match = next((t for t in reversed(turns or []) if t["shown"].strip() == shown), None)
    rating = "up" if data.liked else ("down" if data.liked is False else "cleared")
    entry = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "rating": rating,
             **(match or {"question": None, "answer": shown, "sources": [], "mode": None})}
    entry.pop("shown", None)
    log_feedback(entry)
    gr.Info("Thanks for your feedback!")


def on_mode_change(mode_label, staff_ok):
    """Returns: staff_ok, password row, banner, unlock status, chatbot, sources, turns."""
    keep = gr.update()
    if mode_label == CUSTOMER_LABEL:
        wipe = bool(staff_ok)          # leaving staff mode: lock, and wipe anything that may hold internal answers
        return (False, gr.update(visible=False), banner("customer"), "",
                [] if wipe else keep, SOURCES_EMPTY if wipe else keep, [] if wipe else keep)
    if not STAFF_PASSWORD:             # no password configured: open (demo only)
        return True, gr.update(visible=False), banner("staff_open"), "", keep, keep, keep
    return False, gr.update(visible=True), banner("locked"), "", keep, keep, keep


def on_unlock(password, staff_ok):
    """Checks the staff password. Returns: staff_ok, banner, unlock status, password box, password row."""
    if not (password or "").strip():
        return staff_ok, gr.update(), "⚠️ Please enter the password.", "", gr.update()
    if _check_password(password):
        gr.Info("Staff mode unlocked")
        return True, banner("staff"), "✅ **Password correct.** Staff mode is on.", "", gr.update(visible=False)
    time.sleep(1.0)                    # slows down password guessing
    gr.Warning("Wrong password")
    return False, banner("locked"), "❌ **Wrong password.** Please try again.", "", gr.update(visible=True)


# ---------------------------------------------------------------- UI
def _style() -> dict:
    theme = gr.themes.Soft(primary_hue="blue", secondary_hue="indigo", neutral_hue="slate", radius_size="lg",
                           font=["Segoe UI", "system-ui", "sans-serif"])
    return {"theme": theme, "css": CSS}


_BLOCKS_TAKES_STYLE = "theme" in inspect.signature(gr.Blocks.__init__).parameters   # Gradio 4/5; Gradio 6 uses launch()


def launch_kwargs() -> dict:
    """Pass to .launch(): theme/css location depends on the Gradio version."""
    return {} if _BLOCKS_TAKES_STYLE else _style()


def _make_chatbot():
    kw = dict(show_label=False, height="calc(100vh - 312px)", min_height=300, placeholder=WELCOME, elem_id="chat")
    if "type" in inspect.signature(gr.Chatbot.__init__).parameters:   # Gradio 4/5 need this
        kw["type"] = "messages"
    return gr.Chatbot(**kw)


def build_app(preload: bool = True) -> gr.Blocks:
    if preload:
        get_index()                                       # build/load the index before the first question

    with gr.Blocks(title="ShieldBot - Ceylon Shield Insurance", **(_style() if _BLOCKS_TAKES_STYLE else {})) as demo:
        staff_ok = gr.State(False)
        turns = gr.State([])
        gr.HTML(HERO)

        with gr.Row():
            with gr.Column(scale=7):
                chatbot = _make_chatbot()
                with gr.Row():
                    msg = gr.Textbox(placeholder="Ask about motor, health, life, home or travel insurance…",
                                     show_label=False, scale=6, autofocus=True, container=False)
                    send = gr.Button("Send", variant="primary", scale=1, elem_id="send")
                with gr.Accordion("💡 Try these questions", open=False):
                    gr.Examples(EXAMPLES, inputs=msg, label=None)
            with gr.Column(scale=3):
                mode_banner = gr.HTML(banner("customer"))
                mode = gr.Radio([CUSTOMER_LABEL, STAFF_LABEL], value=CUSTOMER_LABEL, label="Mode")
                with gr.Row(visible=False) as pw_row:
                    password = gr.Textbox(placeholder="Staff password", type="password", show_label=False,
                                          scale=4, container=False)
                    unlock = gr.Button("Unlock", variant="primary", scale=1)
                unlock_status = gr.Markdown("", elem_id="unlock_status")
                gr.Markdown("#### 📚 Sources")
                sources = gr.Markdown(SOURCES_EMPTY, elem_id="sources")
                clear = gr.Button("Clear conversation", size="sm")
        gr.Markdown(f"<small>ShieldBot can make mistakes. For claim decisions or urgent help call "
                    f"<b>{HOTLINE}</b> (24 hours). It does not give financial advice.</small>")

        io = dict(inputs=[msg, chatbot, staff_ok, turns], outputs=[chatbot, msg, sources, turns])
        msg.submit(respond, **io)
        send.click(respond, **io)
        chatbot.like(on_like, [turns], None)
        mode.change(on_mode_change, [mode, staff_ok],
                    [staff_ok, pw_row, mode_banner, unlock_status, chatbot, sources, turns])
        unlock_io = dict(inputs=[password, staff_ok], outputs=[staff_ok, mode_banner, unlock_status, password, pw_row])
        unlock.click(on_unlock, **unlock_io)
        password.submit(on_unlock, **unlock_io)
        clear.click(lambda: ([], "", SOURCES_EMPTY, []), None, [chatbot, msg, sources, turns])
    return demo


if __name__ == "__main__":
    build_app().queue().launch(**launch_kwargs())
