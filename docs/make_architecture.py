"""Generates docs/architecture.png  (run: uv run python docs/make_architecture.py)"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

W, H = 20, 11.2
fig, ax = plt.subplots(figsize=(W, H), dpi=110)
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

C = {"ing": "#DCEBFA", "q": "#E4F3E6", "guard": "#FDECC8", "out": "#F8D9D9", "ui": "#E6DDF5", "line": "#3B4A5A"}

def box(x, y, w, h, text, fc, fs=10.5, bold=False, ec="#3B4A5A"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.18", fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color="#1c2733", linespacing=1.35)

def arrow(x1, y1, x2, y2, style="-|>", color=None, ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color or C["line"], lw=1.5, ls=ls, shrinkA=0, shrinkB=0))

# ---------------------------------------------------------------- title
ax.text(W / 2, H - 0.45, "ShieldBot architecture", ha="center", fontsize=20, fontweight="bold", color="#14202c")
ax.text(W / 2, H - 0.95, "Commercial-level RAG assistant for Ceylon Shield Insurance", ha="center", fontsize=12, color="#44546a")

# ---------------------------------------------------------------- ingestion lane
ax.text(0.4, 9.35, "1  INGESTION  (run once)", fontsize=13, fontweight="bold", color="#1f4e79")
ing = ["Load 26 .md\ndocuments", "Parse YAML front matter\n(status, audience, product,\nversion ...)",
       "Structure-aware chunking\nsplit on headings\ntables kept whole", "Context header per chunk\n(title, product, section)\n+ metadata",
       "Embeddings (OpenAI)\n+ BM25 index\n(disk cache)"]
x = 0.4
for i, t in enumerate(ing):
    box(x, 7.85, 3.35, 1.3, t, C["ing"], 10.2)
    if i < len(ing) - 1:
        arrow(x + 3.35, 8.5, x + 3.75, 8.5)
    x += 3.75

# ---------------------------------------------------------------- query lane 1
ax.text(0.4, 7.25, "2  QUERY PIPELINE  (every question)", fontsize=13, fontweight="bold", color="#1e6b35")
box(0.4, 5.85, 2.7, 1.1, "Customer question\n(+ chat history)", C["q"], 10.5, True)
box(3.55, 5.85, 3.0, 1.1, "Query rewriting\n(memory: follow-up ->\nstandalone question)", C["q"], 10.2)
box(7.0, 5.85, 3.2, 1.1, "Guardrail classifier\nin_scope | out_of_scope |\nfinancial_advice | internal | complaint", C["guard"], 9.8)
box(10.65, 5.85, 3.3, 1.1, "Metadata filters BEFORE search\nstatus = active\naudience = public (customer mode)", C["guard"], 9.8)
box(14.4, 5.85, 2.55, 1.1, "Hybrid search\nBM25 + vector\n(RRF merge)", C["q"], 10.2)
box(17.35, 5.85, 2.3, 1.1, "LLM reranker\ntop 20 -> top 5", C["q"], 10.2)
for a, b in [(3.1, 3.55), (6.55, 7.0), (10.2, 10.65), (13.95, 14.4), (16.95, 17.35)]:
    arrow(a, 6.4, b, 6.4)

# ---------------------------------------------------------------- query lane 2 (right -> left)
box(0.4, 3.85, 5.0, 1.25, "Polite refusal\nout-of-scope question, or internal\n(staff-only) info in customer mode", C["out"], 9.8)
box(6.2, 3.85, 3.5, 1.25, "Grounded answer (LLM)\nonly from numbered passages\ninline citations [1] [2]", C["q"], 10)
box(10.2, 3.85, 3.2, 1.25, "Calculator tools (B4)\npremium / NCB / refund\nexact maths from tables", C["q"], 10)
box(13.85, 3.85, 3.0, 1.25, "Cross-reference expansion\n(\"see ... Section 4\")\nfilters still apply", C["q"], 10)
box(17.35, 3.85, 2.3, 1.25, "Low-confidence gate\nbest score < 3 ->\n\"I don't know\"", C["guard"], 9.8)
arrow(18.5, 5.85, 18.5, 5.1)
arrow(17.35, 4.47, 16.85, 4.47)
arrow(13.85, 4.47, 13.4, 4.47)
arrow(10.2, 4.47, 9.7, 4.47)
ax.text(11.8, 3.55, "money questions only", fontsize=9, style="italic", color="#44546a", ha="center")
arrow(7.6, 5.85, 4.3, 5.1, color="#B04A4A", ls="--")            # classifier -> refusal

# ---------------------------------------------------------------- bottom row
box(0.4, 1.4, 12.2, 1.3, "Gradio chat UI (R11): streams the answer and shows its sources; complaints get a human hand-off line\n"
    "Customer / Staff mode (B1)   |   token streaming (B2)   |   thumbs up/down logging (B5)", C["ui"], 10.5, True)
box(14.0, 1.4, 5.65, 1.3, "\"I don't know\" + hotline\nno relevant document found,\nor the model answers NO_ANSWER", C["out"], 9.8)
arrow(7.95, 3.85, 7.95, 2.7)
arrow(2.9, 3.85, 2.9, 2.7, color="#B04A4A", ls="--")
arrow(18.5, 3.85, 18.0, 2.7, color="#B04A4A", ls="--")
arrow(14.0, 2.05, 12.6, 2.05, color="#B04A4A", ls="--")

# ---------------------------------------------------------------- footer notes
ax.text(0.4, 0.95, "Legend:  blue = ingestion   green = retrieval / answering   amber = guardrails & access control   "
        "red = refusal paths   purple = user interface", fontsize=10, color="#44546a")
ax.text(0.4, 0.5, "Index: 26 documents -> 126 chunks (all 42 tables intact).   Superseded documents are never retrieved by default; "
        "internal documents are never retrieved in customer mode.", fontsize=10, color="#44546a")
fig.savefig("docs/architecture.png", bbox_inches="tight", facecolor="white")
print("saved docs/architecture.png")
