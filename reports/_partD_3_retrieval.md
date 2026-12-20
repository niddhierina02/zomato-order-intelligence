## 3. Retrieval strategies

Four retrievers over the 16 golden questions, all against the `"<doc_id>: <text>"` strings. (a) dense: cosine similarity from the Chroma collection (**tfidf-standin**, see section 2). (b) BM25 (`rank-bm25`, Okapi) over tokens from `re.findall(r"[a-z0-9]+", text.lower())`, so `ZPOL-GC-04` becomes `zpol`, `gc`, `04`; only documents with a positive score are returned. (c) hybrid: reciprocal rank fusion of the top 10 of each, score = 1/(60 + rank in dense) + 1/(60 + rank in BM25). (d) hybrid top 10 re-ordered by a cross-encoder: **no cross-encoder could be downloaded in the build environment, so row (d) is identical to row (c)**; the code path `rerank_search` returns the hybrid order unchanged.

Rank at which the expected document appears (1 = best, `miss` = not in the top 10):

| # | question | expected | (a) dense | (b) BM25 | (c) hybrid RRF | (d) hybrid + cross-encoder |
|---|---|---|---|---|---|---|
| 1 | I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | miss | 8 | miss | miss |
| 2 | How long until my cancelled order's money comes back? | ZPOL-RF-02 | 3 | 3 | 3 | 3 |
| 3 | The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | 1 | 1 | 1 | 1 |
| 4 | My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | 1 | 1 | 1 | 1 |
| 5 | The delivery partner is not picking up calls | ZPOL-DL-02 | 9 | miss | miss | miss |
| 6 | UPI debited my bank but there is no order in the app | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| 7 | Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | 1 | 2 | 1 | 1 |
| 8 | I want all my personal data erased | ZPOL-AC-01 | 1 | miss | 1 | 1 |
| 9 | How can I change the mobile number linked to my profile? | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| 10 | The dal was spoiled, until when can I complain? | ZPOL-QL-01 | 10 | miss | miss | miss |
| 11 | I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | miss | 2 | 8 | 8 |
| 12 | I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| 13 | What does ZPOL-GC-04 say? | ZPOL-GC-04 | 1 | 1 | 1 | 1 |
| 14 | Which form is used for ZF-330 disputes? | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| 15 | On which weekday do partners receive payouts? | ZPOL-RP-09 | 1 | 2 | 1 | 1 |
| 16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

From that table:

| retriever | Hit Rate@3 | MRR |
|---|---|---|
| (a) dense | 0.7500 | 0.7215 |
| (b) BM25 | 0.7500 | 0.6224 |
| (c) hybrid RRF | 0.7500 | 0.7161 |
| (d) hybrid + cross-encoder | 0.7500 | 0.7161 |

Best retriever by Hit Rate@3 then MRR: **(a) dense**. It is the one `answer()` uses (`data/rag_config.json`).

Failure analyses (the questions where some retriever places the expected document outside the top 3, worst first):

- **Q10: "The dal was spoiled, until when can I complain?"** (expected ZPOL-QL-01). Ranks: (a) dense = 10, (b) BM25 = miss, (c) hybrid RRF = miss, (d) hybrid + cross-encoder = miss. Cause: a vocabulary mismatch: the question and the policy share no content word, so any term-matching method has nothing to match. No retriever places it in the top 3, so this is a case none of them fixes. What would fix it is a query rewrite (a model paraphrasing the customer's words into the policy's words) or an alias list that maps customer words to policy words, or real semantic embeddings in place of the TF-IDF stand-in. For this question the alias list would need entries such as: spoiled -> food quality, complain -> complaints.
- **Q5: "The delivery partner is not picking up calls"** (expected ZPOL-DL-02). Ranks: (a) dense = 9, (b) BM25 = miss, (c) hybrid RRF = miss, (d) hybrid + cross-encoder = miss. Cause: a vocabulary mismatch: the question and the policy share no content word, so any term-matching method has nothing to match. No retriever places it in the top 3, so this is a case none of them fixes. What would fix it is a query rewrite (a model paraphrasing the customer's words into the policy's words) or an alias list that maps customer words to policy words, or real semantic embeddings in place of the TF-IDF stand-in. For this question the alias list would need entries such as: delivery partner -> rider, not picking up calls -> cannot be reached.
- **Q1: "I never received the paneer roll I paid for, can I get compensated?"** (expected ZPOL-RF-01). Ranks: (a) dense = miss, (b) BM25 = 8, (c) hybrid RRF = miss, (d) hybrid + cross-encoder = miss. Cause: a vocabulary mismatch: the question and the policy share no content word, so any term-matching method has nothing to match. No retriever places it in the top 3, so this is a case none of them fixes. What would fix it is a query rewrite (a model paraphrasing the customer's words into the policy's words) or an alias list that maps customer words to policy words, or real semantic embeddings in place of the TF-IDF stand-in. For this question the alias list would need entries such as: never received -> missing, compensated -> refund.

## 4. Grounded answers and the similarity-threshold guardrail

`prompts/rag_answer.txt` has a role (policy assistant), the instruction "Answer only using the context below. If the answer is not in the context, say you do not know", the retrieved context and the question. `app.assistant.answer(question)` retrieves the top 3 with the best retriever, builds that prompt and calls the model (the deterministic stub, which returns the top retrieved policy text verbatim with its id).

Guardrail: if the best dense cosine similarity (1 - Chroma distance) is below the threshold, the assistant returns exactly `I don't have information about that. Please contact support.` and generates nothing. `data/oos_questions.json` holds 8 questions that no policy answers: 4 near-domain (food-delivery vocabulary, but something the corpus does not contain) and 4 far-domain.

| threshold | golden answered | out-of-scope refused | combined correct |
|---|---|---|---|
| 0.2500 | 0.7500 | 0.8750 | 0.7917 |
| 0.3000 | 0.6875 | 0.8750 | 0.7500 |
| 0.3500 | 0.3750 | 1.0000 | 0.5833 |
| 0.4000 | 0.3125 | 1.0000 | 0.5417 |
| 0.4500 | 0.2500 | 1.0000 | 0.5000 |
| 0.5000 | 0.1250 | 1.0000 | 0.4167 |

Chosen threshold: **0.25** (highest combined rate; the lowest threshold wins ties). Behaviour on the out-of-scope questions at that threshold:

| question | type | top dense similarity | outcome at chosen threshold |
|---|---|---|---|
| Do you deliver to London? | near-domain | 0.0000 | refused |
| How much does a Gold membership cost for a year? | near-domain | 0.3351 | answered (wrong) |
| Can I schedule an order for next Friday evening? | near-domain | 0.2397 | refused |
| Can I order from a restaurant that is not listed in the app? | near-domain | 0.2078 | refused |
| What is the capital of France? | far-domain | 0.0000 | refused |
| Who won the cricket world cup in 2011? | far-domain | 0.0000 | refused |
| How do I bake a chocolate cake? | far-domain | 0.0000 | refused |
| Explain how photosynthesis works. | far-domain | 0.0000 | refused |

A threshold that is too high refuses real customers who phrased a legitimate question in words the policy does not use, which sends them to a human for no reason. One that is too low lets near-domain questions through, and the assistant then answers confidently from the nearest policy, which is exactly the wrong-answer failure the guardrail exists to stop. The best threshold here is the lowest value in the required sweep, so lower values might do even better; I kept to the specified grid. Note that with a TF-IDF similarity the scores are low in absolute terms and sit close together for near-domain questions, so this guardrail separates far-domain questions much better than near-domain ones.

