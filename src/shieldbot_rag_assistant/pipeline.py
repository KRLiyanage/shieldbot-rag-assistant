"""Step 9c / 11 - The full ShieldBot flow.

question -> rewrite (memory) -> guardrail classify -> [refuse?] -> filters + hybrid search
         -> LLM rerank -> low-confidence gate -> cross-ref expansion -> grounded answer + sources

ask()         -> returns the finished Answer           (evaluation, notebooks)
ask_stream()  -> yields ("token", text) ... ("final", Answer)   (Gradio streaming, B2)
"""
from dataclasses import dataclass, field

from .config import MIN_RERANK_SCORE
from .generate import (build_messages, expand_context, generate_answer, generate_with_tools,
                       sources_used, wants_calculator)
from .guardrails import (FINANCIAL_ADVICE_INSTRUCTION, HANDOFF_MSG, INTERNAL_MSG, NO_ANSWER_MSG,
                         OUT_OF_SCOPE_MSG, classify)
from .index import Index, build_index
from .rerank import rerank
from .retrieve import hybrid_search
from .rewrite import rewrite_query

_INDEX: Index | None = None
_SENTINEL = "NO_ANSWER"


def get_index() -> Index:
    global _INDEX
    if _INDEX is None:
        _INDEX = build_index()
    return _INDEX


@dataclass
class Answer:
    text: str
    sources: list[dict] = field(default_factory=list)
    category: str = "in_scope"
    standalone_question: str = ""
    refused: bool = False                 # refusal / "I don't know" (no grounded answer)
    debug: dict = field(default_factory=dict)

    def markdown(self) -> str:
        if not self.sources:
            return self.text
        src = "\n".join(f"[{s['n']}] {s['citation']}" for s in self.sources)
        return f"{self.text}\n\n**Sources**\n{src}"


@dataclass
class _Prep:
    early: Answer | None = None           # set when we can answer without the LLM (refusals etc.)
    question: str = ""
    standalone: str = ""
    category: str = "in_scope"
    context: list = field(default_factory=list)
    extra: str = ""
    dbg: dict = field(default_factory=dict)


def _prepare(question, history, mode, index, chat_fn, calls) -> _Prep:
    def counted(messages, **kw):
        calls["n"] += 1
        return chat_fn(messages, **kw)

    standalone = rewrite_query(question, history, chat_fn=counted)
    category = classify(standalone, mode, chat_fn=counted)
    base = dict(category=category, standalone_question=standalone)

    if category == "out_of_scope":
        return _Prep(early=Answer(OUT_OF_SCOPE_MSG, refused=True, debug={"llm_calls": calls["n"]}, **base))
    if category == "internal_info":                       # R4 at the answer level
        return _Prep(early=Answer(INTERNAL_MSG, refused=True, debug={"llm_calls": calls["n"]}, **base))

    candidates = hybrid_search(index, standalone, mode)               # R3/R4 filters inside
    top = rerank(standalone, candidates, chat_fn=counted)
    dbg = {"candidates": len(candidates),
           "top": [(h.chunk.citation, h.rerank_score) for h in top],
           "top_files": [h.chunk.doc.source_file for h in top]}

    best = top[0].rerank_score if top else None
    if not top or (best is not None and best < MIN_RERANK_SCORE):     # nothing relevant found
        return _Prep(early=Answer(NO_ANSWER_MSG, refused=True, debug={**dbg, "llm_calls": calls["n"]}, **base))

    return _Prep(question=question, standalone=standalone, category=category,
                 context=expand_context(index, top, candidates, mode),
                 extra=FINANCIAL_ADVICE_INSTRUCTION if category == "financial_advice" else "",
                 dbg=dbg)


def _finish(raw: str, prep: _Prep, calls: dict) -> Answer:
    raw = (raw or "").strip()
    dbg = {**prep.dbg, "context": [h.chunk.citation for h in prep.context], "llm_calls": calls["n"]}
    base = dict(category=prep.category, standalone_question=prep.standalone)
    if raw.startswith(_SENTINEL) or not raw:
        return Answer(NO_ANSWER_MSG, refused=True, debug=dbg, **base)
    text = raw + (HANDOFF_MSG if prep.category == "complaint" else "")     # R9(d) human hand-off
    return Answer(text, sources_used(raw, prep.context), debug=dbg, **base)


def _try_tools(prep: _Prep, index: Index, mode: str, tools_fn, calls: dict) -> str | None:
    """B4: premium / NCB / refund questions are answered with exact calculator tools.
    Any failure returns None -> the normal grounded answer is used instead."""
    if not wants_calculator(prep.standalone, prep.context):
        return None
    if tools_fn is None:
        from .llm import chat_tools as tools_fn
    real_tools_fn = tools_fn

    def tools_fn(msgs, tools):                             # count every model call in the tool loop
        calls["n"] += 1
        return real_tools_fn(msgs, tools)
    try:
        raw = generate_with_tools(prep.question, prep.standalone, prep.context, prep.extra, index, mode, tools_fn)
    except Exception:
        return None
    if raw is not None:
        prep.dbg["calculator"] = True
    return raw


def ask(question: str, history: list[dict] | None = None, mode: str = "customer",
        index: Index | None = None, chat_fn=None, use_tools: bool = True, tools_fn=None) -> Answer:
    if chat_fn is None:
        from .llm import chat as chat_fn
    index = index or get_index()
    calls = {"n": 0}
    prep = _prepare(question, history, mode, index, chat_fn, calls)
    if prep.early:
        return prep.early
    raw = _try_tools(prep, index, mode, tools_fn, calls) if use_tools else None
    if raw is None:
        calls["n"] += 1
        raw = generate_answer(prep.question, prep.standalone, prep.context, prep.extra, chat_fn=chat_fn)
    return _finish(raw, prep, calls)


def ask_stream(question: str, history: list[dict] | None = None, mode: str = "customer",
               index: Index | None = None, chat_fn=None, stream_fn=None,
               use_tools: bool = True, tools_fn=None):
    """Generator: ("token", text)* then ("final", Answer).
    The first ~9 characters are held back so a NO_ANSWER sentinel is never shown to the user."""
    if chat_fn is None:
        from .llm import chat as chat_fn
    index = index or get_index()
    calls = {"n": 0}
    prep = _prepare(question, history, mode, index, chat_fn, calls)
    if prep.early:
        yield "final", prep.early
        return

    if use_tools:                                          # calculator answers are produced in one piece
        raw = _try_tools(prep, index, mode, tools_fn, calls)
        if raw is not None:
            if raw.strip() and not raw.lstrip().startswith(_SENTINEL):
                yield "token", raw
            yield "final", _finish(raw, prep, calls)
            return

    if stream_fn is None:
        from .llm import chat_stream as stream_fn
    calls["n"] += 1
    buf, started = "", False
    try:
        for delta in stream_fn(build_messages(prep.question, prep.standalone, prep.context, prep.extra)):
            buf += delta
            if not started:
                head = buf.lstrip()
                if len(head) < len(_SENTINEL) and _SENTINEL.startswith(head):
                    continue                               # might still turn into NO_ANSWER
                if head.startswith(_SENTINEL):
                    break                                  # refusal: stop streaming it
                started = True
                yield "token", buf
            else:
                yield "token", delta
    except Exception:
        if started:
            raise                                          # failed mid-answer: let the UI show an error
        # Streaming not available for this model/account -> normal (non-streaming) answer
        buf = generate_answer(prep.question, prep.standalone, prep.context, prep.extra, chat_fn=chat_fn) or ""
        if buf.strip() and not buf.lstrip().startswith(_SENTINEL):
            yield "token", buf
        started = True
    if not started and buf.strip() and not buf.lstrip().startswith(_SENTINEL):
        yield "token", buf                                 # very short complete answer
    yield "final", _finish(buf, prep, calls)


if __name__ == "__main__":
    # python -m shieldbot_rag_assistant.pipeline "your question" [--staff]   -> answer + debug info
    # python -m shieldbot_rag_assistant.pipeline                             -> demo questions
    import sys
    args = sys.argv[1:]
    if args:
        _mode = "staff" if "--staff" in args else "customer"
        _q = " ".join(a for a in args if a != "--staff")
        _a = ask(_q, mode=_mode)
        print(_a.markdown())
        print("\n--- debug ---")
        print(f"category={_a.category} refused={_a.refused} llm_calls={_a.debug.get('llm_calls')} "
              f"calculator_used={_a.debug.get('calculator', False)}")
        print(f"standalone: {_a.standalone_question}")
        for cit, sc in _a.debug.get("top", []):
            print(f"  rerank={sc}  {cit}")
        print("context sent to LLM:", _a.debug.get("context"))
        raise SystemExit

    demo = [("What is the waiting period for pre-existing conditions under Health Shield Plus?", "customer"),
            ("What commission do agents earn on life policies?", "customer"),
            ("What is the weather in Colombo today?", "customer"),
            ("Should I put my money in Smart Saver or a bank fixed deposit?", "customer"),
            ("My car was stolen. What should I do and when will I get paid?", "customer"),
            ("What commission do agents earn on life policies?", "staff")]
    for q, mode in demo:
        a = ask(q, mode=mode)
        print(f"\n=== [{mode}] {q}\n(category={a.category}, refused={a.refused}, "
              f"llm_calls={a.debug.get('llm_calls')})\n{a.markdown()}")
