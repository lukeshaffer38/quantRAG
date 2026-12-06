# Evaluation results

Dense embedder: `lsa`; generator: `extractive`.

## Retrieval (answerable questions)

| chunking/retriever | chunks | recall@1 | recall@3 | recall@5 | MRR | recall@5 exact | recall@5 paraphrase |
|---|---|---|---|---|---|---|---|
| section/bm25 | 32 | 0.87 | 0.97 | 0.97 | 0.91 | 1.00 | 0.94 |
| section/dense | 32 | 0.90 | 0.97 | 0.97 | 0.93 | 1.00 | 0.94 |
| section/hybrid | 32 | 0.90 | 0.97 | 0.97 | 0.93 | 1.00 | 0.94 |
| fixed/bm25 | 16 | 0.87 | 0.94 | 0.97 | 0.91 | 1.00 | 0.94 |
| fixed/dense | 16 | 0.90 | 0.97 | 0.97 | 0.94 | 1.00 | 0.94 |
| fixed/hybrid | 16 | 0.87 | 0.97 | 1.00 | 0.93 | 1.00 | 1.00 |

## End-to-end (hybrid, section chunks, min_support=0.6)

- Answered 90% of 31 answerable questions; a cited passage is the gold section for 87%.
- Refused 83% of 6 out-of-collection questions.
- Invalid citations returned: 0. Median latency: 2 ms.

## Refusal threshold sweep

| min_support | answered | gold cited | refused (unanswerable) |
|---|---|---|---|
| 0.3 | 100% | 90% | 67% |
| 0.4 | 97% | 87% | 67% |
| 0.5 | 97% | 87% | 67% |
| 0.6 | 90% | 87% | 83% |
| 0.7 | 77% | 77% | 100% |
| 0.8 | 65% | 65% | 100% |
