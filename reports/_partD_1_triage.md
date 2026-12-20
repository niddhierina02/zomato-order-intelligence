## 1. Ticket triage with prompts

Two prompt templates, `prompts/triage_zero_shot.txt` and `prompts/triage_few_shot.txt` (same text plus six worked examples, one per category). Each has an explicit role, the task, the six labels with one-line descriptions, the constraint to pick exactly one, and a JSON output format with one key `category`. `classify_ticket(text, prompt)` runs the model greedily (deterministic), parses the JSON, checks that the label is one of the six and counts anything else as an invalid output.

**Backend: `deterministic-stub`.** No language model was available in the build environment, so the model is the deterministic stub allowed by the brief. It reads the label descriptions from the prompt (and, in the few-shot prompt, also the six examples) and scores the ticket by weighted word overlap. It is therefore a stand-in for in-context learning, not a measurement of what a real LLM would do, and the accuracy figures below should be read that way.

Evaluation set: `tickets.sample(100, random_state=42)`, the same 100 tickets for both prompts. The few-shot examples were chosen from tickets whose **text** is not in those 100 (compared by text, not ticket_id, because the 600 tickets repeat about 172 distinct strings); the script asserts this. Every category has at least 11 unused distinct texts. Example tickets used: "delivery time keeps increasing" (delivery_delay); "I want my money back" (refund); "received a different dish very disappointed" (wrong_item); "payment failed twice on UPI" (payment_failure); "the food was cold and stale" (food_quality); "OTP not coming to my number order placed yesterday" (account).

| prompt | accuracy | invalid-output rate |
|---|---|---|
| zero-shot | 0.9400 | 0.0000 |
| few-shot | 0.8400 | 0.0000 |

### zero-shot: per-class precision and recall

| class | support | precision | recall |
|---|---|---|---|
| delivery_delay | 18 | 0.7826 | 1.0000 |
| refund | 13 | 0.9167 | 0.8462 |
| wrong_item | 18 | 1.0000 | 1.0000 |
| payment_failure | 23 | 1.0000 | 1.0000 |
| food_quality | 15 | 1.0000 | 1.0000 |
| account | 13 | 1.0000 | 0.6923 |

Confusion matrix, zero-shot (rows actual, columns predicted; the extra column counts invalid outputs):

| actual | delivery_delay | refund | wrong_item | payment_failure | food_quality | account | invalid |
|---|---|---|---|---|---|---|---|
| delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 | 0 |
| refund | 2 | 11 | 0 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 15 | 0 | 0 |
| account | 3 | 1 | 0 | 0 | 0 | 9 | 0 |

### few-shot: per-class precision and recall

| class | support | precision | recall |
|---|---|---|---|
| delivery_delay | 18 | 0.7500 | 0.8333 |
| refund | 13 | 0.8750 | 0.5385 |
| wrong_item | 18 | 0.8947 | 0.9444 |
| payment_failure | 23 | 1.0000 | 1.0000 |
| food_quality | 15 | 1.0000 | 0.8667 |
| account | 13 | 0.5294 | 0.6923 |

Confusion matrix, few-shot (rows actual, columns predicted; the extra column counts invalid outputs):

| actual | delivery_delay | refund | wrong_item | payment_failure | food_quality | account | invalid |
|---|---|---|---|---|---|---|---|
| delivery_delay | 15 | 0 | 0 | 0 | 0 | 3 | 0 |
| refund | 2 | 7 | 2 | 0 | 0 | 2 | 0 |
| wrong_item | 0 | 0 | 17 | 0 | 0 | 1 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 13 | 2 | 0 |
| account | 3 | 1 | 0 | 0 | 0 | 9 | 0 |

**What the examples changed.** The few-shot prompt changed the prediction for 10 of the 100 tickets: 0 went from wrong to right and 10 from right to wrong, so accuracy moved from 0.94 to 0.84 and the invalid rate from 0.00 to 0.00. In this run the examples lowered the result. The most frequent few-shot errors are account -> delivery_delay (3), delivery_delay -> account (3), refund -> wrong_item (2). The reason is visible in the example texts: each one carries a filler ending such as 'urgent' or 'please help', and the stub treats every word of an example as evidence for that example's label, so a filler word that happens to appear in a ticket of another category pulls it toward the wrong label. A real instruction-tuned model would normally ignore the filler, so this finding describes the stub, not LLMs in general. What it does show honestly is that worked examples are not automatically better: they add information, and they add noise, and only an evaluation like this one tells you which dominates.

