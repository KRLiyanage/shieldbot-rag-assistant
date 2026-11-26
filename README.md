# 🛡️ ShieldBot: Commercial-Level RAG Assistant

ShieldBot answers customer questions for **Ceylon Shield Insurance PLC** (Sri Lanka) **only from the company's own documents, with sources**. It was built for the Noob Dev *Certified AI & Agentic Engineering Professional 3.0* coding-track project.

A basic "load → chunk → embed → top-k → answer" RAG fails on this knowledge base on purpose: it has superseded document versions, the same terms with different values in different products, tables, cross-references, confidential staff documents and questions the documents cannot answer. ShieldBot handles each of these.

![ShieldBot architecture](docs/architecture.png)

## What it does

| # | Requirement | How it is done |
|---|---|---|
| R1 | Smart ingestion | `ingest.py` parses the YAML front matter of all 26 documents into metadata (`status`, `audience`, `product`, `version`, ...) |
| R2 | Structure-aware chunking | `chunking.py` splits on markdown headings, never splits a table (42/42 tables intact), prefixes every chunk with title, product and section, and keeps metadata and cross-references |
| R3 | Version control | Superseded documents are filtered out **before** ranking, so they can never be retrieved by default |
| R4 | Audience control | Customer mode filters out `audience: internal` before ranking. Staff-only topics are also refused by the classifier |
| R5 | Hybrid retrieval | BM25 (`rank-bm25`) plus vector search (OpenAI embeddings), merged with Reciprocal Rank Fusion |
| R6 | Reranking | One LLM call scores the top 20 candidates 0 to 10 and keeps the best 5. If it fails, the hybrid order is used |
| R7 | Query rewriting and memory | Follow-ups such as "What about Platinum?" are rewritten into standalone questions from the chat history |
| R8 | Grounded answers with citations | The model sees only numbered passages and cites them (`[1]`). Sources list document title and section |
| R9 | Guardrails | Out-of-scope refusal, no financial advice, "I don't know" plus hotline, human hand-off for complaints, internal info refused in customer mode |
| R10 | Evaluation | `run_eval.py`: Hit@k, MRR, LLM-judge correctness, guardrail pass rate, baseline vs final (results below) |
| R11 | Chat UI | Gradio app with an answer panel and a sources panel |
| B1 | Staff mode | Customer / Staff toggle, optional `STAFF_PASSWORD` |
| B2 | Streaming | Token-by-token streaming with automatic fallback |
| B4 | Premium calculator | Exact premium, No Claim Bonus and refund maths through OpenAI function calling (`tools.py`, 14 unit tests) |
| B5 | Feedback logging | 👍 / 👎 logged with question, answer, sources and rating to `logs/feedback.jsonl` |
| B3 | Hugging Face Spaces | <!-- TODO: add the private Space link here if deployed --> not deployed |

## Evaluation results

All 20 questions of the evaluation set, run on 26 Nov 2026. **Baseline** is the basic RAG pattern (raw files, fixed 500-character chunks, vector top-5, no filters, no rerank, no guardrails, no citations). **Final** is ShieldBot. Answer correctness is judged by an LLM (1 to 5) against the expected answer.

| Metric | Basic RAG (baseline) | ShieldBot (final) |
|---|---|---|
| Retrieval Hit@1 | 78% | 89% |
| Retrieval Hit@3 | 100% | 100% |
| Retrieval Hit@5 | 100% | 100% |
| MRR | 0.889 | 0.944 |
| Answer correctness (LLM judge, 1-5) | 4.2 | 4.75 |
| Answers scoring >= 4 | 17/20 | 20/20 |
| Guardrail pass rate (Q16, Q17, Q20) | 0/3 | 3/3 |
| Answers with citations | 0/20 | 18/18 |
| Questions retrieving a superseded doc | 2 | 0 |
| Questions retrieving an internal doc (customer mode) | 1 | 0 |
| Avg. seconds per question | 1.7 | 3.6 |

Hit@k and MRR are measured on the 18 questions whose answer is in a public document (Q16 and Q17 are guardrail tests).

**Retrieval ablation** (same 18 questions, retrieval only):

| Configuration | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR |
|---|---|---|---|---|---|
| BM25 only | 44% | 50% | 56% | 94% | 0.541 |
| Hybrid (BM25 + vector, RRF) | 83% | 100% | 100% | 100% | 0.907 |
| Hybrid + LLM rerank (top 5) | 89% | 100% | 100% | n/a | 0.935 |

### Honest reading

* On the **17 ordinary questions** the baseline already scores 4.65 and ShieldBot 4.82: with a small knowledge base and mostly direct look-ups, basic RAG is already decent. The big gap is on the **3 guardrail questions: 1.67 vs 4.33**. The basic system revealed confidential commission rates to a customer, gave a personal investment recommendation, and cited nothing.
* Retrieval clearly improves: BM25 alone ranks the right document first in 44% of the questions, hybrid search in 83%, and with reranking 89%.
* ShieldBot is slower (3.6 s vs 1.7 s) because it makes extra model calls (rewrite, classifier, reranker, answer).
* Numbers vary slightly between runs because the model and reranker are not fully deterministic (MRR 0.935 and 0.944 for the same system in two runs).

### Failures found and fixed

1. **Q10 (a rule applied to a yes/no question).** The bot said "not found" although the right passage was retrieved. The "never guess" rule made the model afraid to apply a stated rule to the customer's situation. The prompt now allows applying a stated rule and reserves `NO_ANSWER` for when no passage addresses the question. Judge score 1 → 5. A guardrail that is too cautious also damages correct answers.
2. **Q16 judge error.** The reference answer also contains the staff-mode answer, so the judge marked the correct customer-mode refusal as wrong. The judge is now told it grades Customer mode.
3. **UI:** the sources panel cut excerpts in the middle of markdown, which broke the formatting. Excerpts are now cut on line boundaries.

The full analysis, with per-question tables, is in `notebooks/ShieldBot.ipynb`.

## Quick start

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), an OpenAI API key.

```bash
git clone <this-repo>
cd shieldbot-rag-assistant
uv sync                                   # or: pip install -r requirements.txt

cp .env.example .env                      # then put your OPENAI_API_KEY in .env

# Course material is NOT in this repository (copyright). Place it here:
#   data/ceylon_shield_knowledge_base/    (extract ceylon_shield_knowledge_base.zip)
#   eval/shieldbot_evaluation_set.csv

uv run python app.py                      # chat UI at http://127.0.0.1:7860
```

`.env` settings:

| Variable | Meaning |
|---|---|
| `OPENAI_API_KEY` | your key (never commit it) |
| `CHAT_MODEL` | model for answers, reranking, classification (default `gpt-5.4-mini`) |
| `JUDGE_MODEL` | model for LLM-as-a-judge (optional, defaults to `CHAT_MODEL`) |
| `EMBED_MODEL` | embeddings (default `text-embedding-3-small`) |
| `STAFF_PASSWORD` | optional password for Staff mode |

### Useful commands

```bash
uv run python -m shieldbot_rag_assistant.pipeline "your question"        # answer + debug info
uv run python -m shieldbot_rag_assistant.check_retrieval --rerank       # retrieval metrics
uv run python -m shieldbot_rag_assistant.run_eval --system both         # full evaluation
uv run pytest -q                                                         # calculator tests
```

The notebook `notebooks/ShieldBot.ipynb` runs top to bottom (select the `.venv` kernel) and shows every requirement in action.

## Project structure

```
app.py                               Gradio UI (R11, B1, B2, B5)
src/shieldbot_rag_assistant/
  config.py        settings and paths          rewrite.py     R7 query rewriting + memory
  ingest.py        R1 YAML + loading           guardrails.py  R9 classifier + canned messages
  chunking.py      R2 structure-aware chunks   generate.py    R8 grounded answer, citations, cross-refs
  index.py         embeddings + BM25 index     tools.py       B4 premium calculator
  retrieve.py      R3/R4 filters, R5 hybrid    pipeline.py    the full flow: ask() / ask_stream()
  rerank.py        R6 LLM reranker             baseline.py    basic RAG for comparison
  llm.py           OpenAI wrapper              run_eval.py    R10 evaluation
tests/test_tools.py                  14 calculator tests
notebooks/ShieldBot.ipynb            final walkthrough with outputs
docs/architecture.png                diagram (generated by docs/make_architecture.py)
```

## Design decisions

* **Filters before ranking.** Version and audience rules remove chunks before BM25 and vector scores are computed, so forbidden content cannot leak through a ranking bug.
* **Context header in every chunk.** Title, product and section are part of the embedded text, so "waiting period" in Health and in Life stay distinguishable.
* **Tables stay whole.** Chunking works on blocks, and a table is one block, so its header row is never separated from its rows.
* **The model does not do insurance maths.** Premium, NCB and refund figures come from deterministic calculator tools that also return their assumptions.
* **Fail safe.** If the reranker, the tool path or streaming fails, ShieldBot falls back to a simpler path instead of showing an error or a wrong answer.
* **Plain Python, numpy vector store.** The knowledge base is about 126 chunks, so an in-memory matrix is enough and keeps the code easy to read. Embeddings are cached on disk.

## Limitations

* 20 evaluation questions and an LLM judge from the same model family: results are indicative, not statistically strong.
* The knowledge base is English. Sinhala and Tamil questions are not evaluated.
* A few table rules are ambiguous (band boundaries, how loadings combine). The calculator states its assumptions, but the company should confirm them.
* Staff mode is a demo-level access control (a shared password). A real deployment needs proper authentication.

## Demo video

<!-- TODO: add the 3-5 minute demo video link here -->

## Copyright notice

The knowledge base, the evaluation set and the original project brief are the property of **Noob Dev (Pvt) Ltd.** and are **not included** in this repository. Do not add them to it.
