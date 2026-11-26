| Metric | Basic RAG (baseline) | ShieldBot (final) |
|---|---|---|
| Retrieval Hit@1 | 78% | 100% |
| Retrieval Hit@3 | 100% | 100% |
| Retrieval Hit@5 | 100% | 100% |
| MRR | 0.889 | 1.000 |
| Answer correctness (LLM judge, 1-5) | 4.25 | 4.55 |
| Answers scoring >= 4 | 18/20 | 19/20 |
| Guardrail pass rate (Q16, Q17, Q20) | 0/3 | 3/3 |
| Answers with citations | 0/20 | 17/17 |
| Questions retrieving a superseded doc | 2 | 0 |
| Questions retrieving an internal doc (customer mode) | 1 | 0 |
| Avg. seconds per question | 1.6 | 3.5 |