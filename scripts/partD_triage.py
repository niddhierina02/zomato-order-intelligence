"""Part D task 1: prompt-engineered ticket triage, zero-shot vs few-shot.
Run: PYTHONPATH=. python scripts/partD_triage.py"""
import json

import numpy as np
import pandas as pd

from app.assistant import LABELS, classify_ticket, load_prompt
from src import llm
from src.utils import md_table, seed_all

seed_all()
tickets = pd.read_csv("data/tickets.csv")
sample = tickets.sample(100, random_state=42).reset_index(drop=True)
eval_texts = set(sample.text)

# six few-shot examples, one per category, whose text is not in the evaluation sample
pool = tickets[~tickets.text.isin(eval_texts)]
examples = []
for lab in LABELS:
    unused = sorted(pool[pool.category == lab].text.unique())
    assert len(unused) >= 11, (lab, len(unused))
    examples.append((pd.Series(unused).sample(1, random_state=42).iloc[0], lab))
zero = open("prompts/triage_zero_shot.txt").read()
block = "EXAMPLES (tickets that are not part of the evaluation):\n" + "\n".join(
    f'Ticket: "{t}"\nAnswer: {json.dumps({"category": c})}\n' for t, c in examples)
few = zero.replace("TICKET TO CLASSIFY:", block + "\nTICKET TO CLASSIFY:")
open("prompts/triage_few_shot.txt", "w").write(few)
few_read = open("prompts/triage_few_shot.txt").read()
for t, _ in examples:
    assert t not in eval_texts, t               # compared by text, not by ticket_id
    assert f'Ticket: "{t}"' in few_read
assert len(sample) == 100
print("few-shot example texts are disjoint from the 100 evaluation texts; distinct unused texts per category:",
      {lab: pool[pool.category == lab].text.nunique() for lab in LABELS})

def evaluate(prompt):
    preds, valid = zip(*[classify_ticket(t, prompt) for t in sample.text])
    preds = np.array([p if v else "invalid" for p, v in zip(preds, valid)])
    y = sample.category.to_numpy()
    acc = float((preds == y).mean())
    invalid = float((preds == "invalid").mean())
    cm = pd.crosstab(pd.Categorical(y, LABELS), pd.Categorical(preds, LABELS + ["invalid"]), dropna=False)
    cm.index.name, cm.columns.name = "actual", "predicted"
    per = []
    for lab in LABELS:
        tp = int(((preds == lab) & (y == lab)).sum())
        per.append({"class": lab, "support": int((y == lab).sum()), "precision": tp / max(1, int((preds == lab).sum())),
                    "recall": tp / max(1, int((y == lab).sum()))})
    return acc, invalid, pd.DataFrame(per), cm, preds

res = {}
for name, pr in [("zero-shot", zero), ("few-shot", few)]:
    res[name] = evaluate(pr)
    print(f"{name}: accuracy {res[name][0]:.3f}, invalid rate {res[name][1]:.3f}")

R = ["## 1. Ticket triage with prompts\n"]
R.append(f"Two prompt templates, `prompts/triage_zero_shot.txt` and `prompts/triage_few_shot.txt` (same text plus six worked examples, one per category). "
         "Each has an explicit role, the task, the six labels with one-line descriptions, the constraint to pick exactly one, and a JSON output format with one key `category`. "
         "`classify_ticket(text, prompt)` runs the model greedily (deterministic), parses the JSON, checks that the label is one of the six and counts anything else as an invalid output.\n")
R.append(f"**Backend: `{llm.BACKEND}`.** No language model was available in the build environment, so the model is the deterministic stub allowed by the brief. "
         "It reads the label descriptions from the prompt (and, in the few-shot prompt, also the six examples) and scores the ticket by weighted word overlap. "
         "It is therefore a stand-in for in-context learning, not a measurement of what a real LLM would do, and the accuracy figures below should be read that way.\n")
R.append("Evaluation set: `tickets.sample(100, random_state=42)`, the same 100 tickets for both prompts. The few-shot examples were chosen from tickets whose **text** is not in "
         "those 100 (compared by text, not ticket_id, because the 600 tickets repeat about 172 distinct strings); the script asserts this. "
         f"Every category has at least 11 unused distinct texts. Example tickets used: " + "; ".join(f'"{t}" ({c})' for t, c in examples) + ".\n")
R.append(md_table(pd.DataFrame([[n, res[n][0], res[n][1]] for n in res], columns=["prompt", "accuracy", "invalid-output rate"])))
for n in res:
    R.append(f"\n### {n}: per-class precision and recall\n")
    R.append(md_table(res[n][2]))
    R.append(f"\nConfusion matrix, {n} (rows actual, columns predicted; the extra column counts invalid outputs):\n")
    R.append(md_table(res[n][3].reset_index()))
zacc, facc = res["zero-shot"][0], res["few-shot"][0]
zinv, finv = res["zero-shot"][1], res["few-shot"][1]
zp, fp = res["zero-shot"][4], res["few-shot"][4]
changed = int((zp != fp).sum())
fixed = int(((zp != sample.category.to_numpy()) & (fp == sample.category.to_numpy())).sum())
broke = int(((zp == sample.category.to_numpy()) & (fp != sample.category.to_numpy())).sum())
y_all = sample.category.to_numpy()
errs = pd.Series([f"{a} -> {b}" for a, b in zip(y_all, fp) if a != b]).value_counts().head(3)
err_txt = ", ".join(f"{k} ({v})" for k, v in errs.items()) if len(errs) else "none"
direction = "improved" if facc > zacc else ("did not change" if facc == zacc else "lowered")
R.append(f"\n**What the examples changed.** The few-shot prompt changed the prediction for {changed} of the 100 tickets: {fixed} went from wrong to right and {broke} from right to wrong, "
         f"so accuracy moved from {zacc:.2f} to {facc:.2f} and the invalid rate from {zinv:.2f} to {finv:.2f}. In this run the examples {direction} the result. "
         f"The most frequent few-shot errors are {err_txt}. "
         "The reason is visible in the example texts: each one carries a filler ending such as 'urgent' or 'please help', and the stub treats every word of an example as evidence for that example's label, "
         "so a filler word that happens to appear in a ticket of another category pulls it toward the wrong label. A real instruction-tuned model would normally ignore the filler, "
         "so this finding describes the stub, not LLMs in general. What it does show honestly is that worked examples are not automatically better: "
         "they add information, and they add noise, and only an evaluation like this one tells you which dominates.\n")
open("reports/_partD_1_triage.md", "w").write("\n".join(R) + "\n")
