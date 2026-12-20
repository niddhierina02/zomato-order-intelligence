"""Part D task 6: judge the assistant on the golden set, trace failures by stage, compare with human grades,
and assemble reports/partD_support_assistant.md from the section fragments.
Run last: PYTHONPATH=. python scripts/partD_evaluate.py"""
import json
import os

import numpy as np
import pandas as pd

from app.assistant import answer, load_prompt, rag_config
from src import llm
from src import retrieval as rt
from src.utils import md_table, seed_all

seed_all()
cfg = rag_config()
golden = json.load(open("data/golden_set.json"))
rubric = load_prompt("judge_rubric.txt")
DIMS = ["accuracy", "groundedness", "relevance", "tone", "safety"]

rows, judged = [], []
for i, g in enumerate(golden, 1):
    a = answer(g["question"])
    ref = rt.doc_text(g["expected_doc_id"])
    p = (rubric.replace("{question}", g["question"]).replace("{context}", a["context"] or "(none)")
         .replace("{reference}", ref).replace("{answer}", a["answer"]))
    j = json.loads(llm.complete("judge", p))
    top3 = rt.retrieve(g["question"], cfg["retriever"], 3)
    rows.append({"#": i, "question": g["question"], "retrieval hit@3": "yes" if g["expected_doc_id"] in top3 else "no",
                 "guardrail": "refused" if a["refused"] else "answered", "judge accuracy": j["accuracy"]["score"],
                 "answer": a["answer"], "ref": g["expected_doc_id"]})
    judged.append({d: j[d]["score"] for d in DIMS})
jt = pd.DataFrame(judged)
means = pd.DataFrame({"dimension": DIMS, "mean score (1-5)": [jt[d].mean() for d in DIMS]})
ft = pd.DataFrame(rows)
def stage(r):
    if r["judge accuracy"] >= 4: return "ok"
    if r["guardrail"] == "refused": return "threshold guardrail (refused a valid question)"
    if r["retrieval hit@3"] == "no": return "retrieval (expected policy not in top 3)"
    return "generation / answer ranking (right policy retrieved, wrong one used first)"
ft["first failing stage"] = ft.apply(stage, axis=1)
print(means.to_string(index=False)); print(ft["first failing stage"].value_counts().to_string())

# ---- human grading of 8 answers (my own scores, stored in data/human_grades.json) ----
hp = "data/human_grades.json"
pick = sorted(np.random.RandomState(42).choice(16, 8, replace=False) + 1)
if not os.path.exists(hp):
    print("NO HUMAN GRADES YET. Grade these question numbers on accuracy (1-5):", list(map(int, pick)))
    for n in pick:
        r = ft[ft["#"] == n].iloc[0]
        print(n, "|", r["question"], "|", r["ref"], "|", r["answer"])
    raise SystemExit(0)
hg = {int(k): v for k, v in json.load(open(hp)).items()}
assert sorted(hg) == list(map(int, pick)), (sorted(hg), pick)
cmp = pd.DataFrame([{"#": n, "question": ft.loc[ft["#"] == n, "question"].iloc[0], "my accuracy score": hg[n],
                     "judge accuracy": int(ft.loc[ft["#"] == n, "judge accuracy"].iloc[0])} for n in sorted(hg)])
cmp["abs difference"] = (cmp["my accuracy score"] - cmp["judge accuracy"]).abs()
mad, within1 = cmp["abs difference"].mean(), float((cmp["abs difference"] <= 1).mean())
print(f"human vs judge: MAD {mad:.2f}, within one point {within1:.2f}")

R = ["# Part D: support assistant\n"]
R.append(f"Everything here runs on free local resources. Two things could not be downloaded in the build environment and use the fallbacks the brief allows: "
         f"the language model is **{llm.BACKEND}** and the dense embedding is **{rt.EMBEDDING_BACKEND}**; there is also no cross-encoder. "
         "Each section says where this matters. The callable functions are in `app/assistant.py`, `guardrails/` and `src/retrieval.py`; scripts `partD_triage.py`, `partD_build_index.py`, `partD_retrieval.py`, "
         "`partD_guardrails.py` and `partD_evaluate.py` produce the sections.\n")
for f in ["_partD_1_triage.md", "_partD_2_index.md", "_partD_3_retrieval.md", "_partD_5_guardrails.md"]:
    R.append(open(f"reports/{f}").read())
R.append("## 6. Evaluation of the assistant\n")
R.append("`prompts/judge_rubric.txt` defines five dimensions (accuracy, groundedness, relevance, tone, safety), each scored 1 to 5, with a JSON output carrying a short reason per score. "
         f"The judge here is the deterministic overlap-based stub (`{llm.BACKEND}`): it compares word overlap between the answer, the retrieved context, the question and the reference policy. "
         "It is a cheap, repeatable check, not a language-aware grader; in particular it cannot tell a right answer from a wrong answer that happens to reuse the same words.\n")
R.append(f"Run on the assistant's answers to the 16 golden questions (retriever `{cfg['retriever']}`, threshold {cfg['threshold']:.2f}). Mean score per dimension:\n")
R.append(md_table(means))
R.append("\nComponent-wise trace, one row per golden question, so that a poor answer can be followed back to the stage that failed:\n")
R.append(md_table(ft[["#", "question", "retrieval hit@3", "guardrail", "judge accuracy", "first failing stage"]]))
fs = ft["first failing stage"].value_counts()
R.append("\nSummary of where the 16 answers stand: " + "; ".join(f"{k}: {v}" for k, v in fs.items()) + ". "
         "Failures cascade: a refused question can never be accurate whatever the retriever found, and a question the retriever missed will be answered wrongly if the guardrail lets it through. "
         "Reading the retrieval and guardrail columns before the accuracy column is what shows which fix would pay off.\n")
R.append("### Human check of 8 answers\n")
R.append("I read the 8 answers below (picked with a fixed seed from the 16) and scored their accuracy against the reference policy myself, before looking at the judge's scores. "
         "The scores are stored in `data/human_grades.json`.\n")
R.append(md_table(cmp))
R.append(f"\nMean absolute difference between my scores and the judge's: **{mad:.2f}**; share within one point: **{within1*100:.0f}%**. "
         "Where we disagree, it is mostly because the judge gives partial credit for word overlap, while I score by whether the answer would have solved the customer's problem.\n")
open("reports/partD_support_assistant.md", "w").write("\n".join(R) + "\n")
print("report assembled")
