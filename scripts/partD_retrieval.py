"""Part D tasks 3 and 4: four retrievers over the golden set, and the similarity-threshold guardrail.
Run: PYTHONPATH=. python scripts/partD_retrieval.py"""
import json
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src import retrieval as rt
from src.utils import md_table, seed_all

seed_all()
golden = json.load(open("data/golden_set.json"))
oos = json.load(open("data/oos_questions.json"))
assert sum(o["type"] == "near-domain" for o in oos) >= 3 and sum(o["type"] == "far-domain" for o in oos) >= 3 and len(oos) == 8
names = {"dense": "(a) dense", "bm25": "(b) BM25", "hybrid": "(c) hybrid RRF", "rerank": "(d) hybrid + cross-encoder"}

ranks = {m: [] for m in names}
for g in golden:
    for m in names:
        ids = rt.retrieve(g["question"], m, 10)
        ranks[m].append(ids.index(g["expected_doc_id"]) + 1 if g["expected_doc_id"] in ids else None)
tbl = pd.DataFrame({"#": range(1, 17), "question": [g["question"] for g in golden], "expected": [g["expected_doc_id"] for g in golden],
                    **{names[m]: [r if r else "miss" for r in ranks[m]] for m in names}})
summ = []
for m in names:
    r = ranks[m]
    summ.append({"retriever": names[m], "Hit Rate@3": float(np.mean([x is not None and x <= 3 for x in r])),
                 "MRR": float(np.mean([1 / x if x else 0 for x in r]))})
summ = pd.DataFrame(summ)
print(summ.to_string(index=False))
best = max(["dense", "bm25", "hybrid", "rerank"], key=lambda m: (summ.set_index("retriever").loc[names[m], "Hit Rate@3"],
                                                             summ.set_index("retriever").loc[names[m], "MRR"],
                                                             -["dense", "bm25", "hybrid", "rerank"].index(m)))
print("best retriever:", best)

# ---- failure analyses ----
def content(t):
    return {w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in ENGLISH_STOP_WORDS}
worst = sorted(range(16), key=lambda i: -min(max([r or 99 for r in [ranks[m][i] for m in names]]), 99))
bad = [i for i in range(16) if any((ranks[m][i] is None or ranks[m][i] > 3) for m in names)]
bad = sorted(bad, key=lambda i: -sum((ranks[m][i] or 11) for m in names))[:3]
HINTS = {10: "spoiled -> food quality, complain -> complaints", 5: "delivery partner -> rider, not picking up calls -> cannot be reached",
         1: "never received -> missing, compensated -> refund"}      # read off the three questions by hand
fails = []
for i in bad:
    g = golden[i]
    shared = content(g["question"]) & content(rt.INDEXED[rt.IDS.index(g["expected_doc_id"])])
    rs = {names[m]: (ranks[m][i] or "miss") for m in names}
    fixers = [names[m] for m in names if ranks[m][i] and ranks[m][i] <= 3]
    cause = ("a vocabulary mismatch: the question and the policy share no content word, so any term-matching method has nothing to match"
             if not shared else f"too little exact-term overlap: the only shared content words are {sorted(shared)}, against many other policies that share common words like 'order' or 'delivery'")
    fix = (f"It is fixed in the top 3 by {', '.join(fixers)}." if fixers else
           "No retriever places it in the top 3, so this is a case none of them fixes. What would fix it is a query rewrite (a model paraphrasing the customer's words into the policy's words) "
           "or an alias list that maps customer words to policy words, or real semantic embeddings in place of the TF-IDF stand-in.")
    if i + 1 in HINTS:
        fix += f" For this question the alias list would need entries such as: {HINTS[i+1]}."
    fails.append(f"- **Q{i+1}: \"{g['question']}\"** (expected {g['expected_doc_id']}). Ranks: " + ", ".join(f"{k} = {v}" for k, v in rs.items()) + f". Cause: {cause}. {fix}")

# ---- guardrail threshold sweep ----
gtop = np.array([rt.dense_search(g["question"], 1)[0][1] for g in golden])
otop = np.array([rt.dense_search(o["question"], 1)[0][1] for o in oos])
sw = []
for t in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
    ans = float((gtop >= t).mean()); ref = float((otop < t).mean())
    sw.append({"threshold": t, "golden answered": ans, "out-of-scope refused": ref, "combined correct": ((gtop >= t).sum() + (otop < t).sum()) / 24})
sw = pd.DataFrame(sw)
chosen = float(sw.loc[sw["combined correct"].idxmax(), "threshold"])        # idxmax returns the first (lowest) on ties
print(sw.to_string(index=False), "\nchosen", chosen)
json.dump({"retriever": best, "threshold": chosen, "embedding_backend": rt.EMBEDDING_BACKEND}, open("data/rag_config.json", "w"), indent=1)
oos_tbl = pd.DataFrame({"question": [o["question"] for o in oos], "type": [o["type"] for o in oos], "top dense similarity": otop,
                        "outcome at chosen threshold": ["refused" if s < chosen else "answered (wrong)" for s in otop]})

R = ["## 3. Retrieval strategies\n"]
R.append(f"Four retrievers over the 16 golden questions, all against the `\"<doc_id>: <text>\"` strings. (a) dense: cosine similarity from the Chroma collection (**{rt.EMBEDDING_BACKEND}**, see section 2). "
         "(b) BM25 (`rank-bm25`, Okapi) over tokens from `re.findall(r\"[a-z0-9]+\", text.lower())`, so `ZPOL-GC-04` becomes `zpol`, `gc`, `04`; only documents with a positive score are returned. "
         "(c) hybrid: reciprocal rank fusion of the top 10 of each, score = 1/(60 + rank in dense) + 1/(60 + rank in BM25). "
         "(d) hybrid top 10 re-ordered by a cross-encoder: **no cross-encoder could be downloaded in the build environment, so row (d) is identical to row (c)**; "
         "the code path `rerank_search` returns the hybrid order unchanged.\n")
R.append("Rank at which the expected document appears (1 = best, `miss` = not in the top 10):\n")
R.append(md_table(tbl))
R.append("\nFrom that table:\n")
R.append(md_table(summ))
R.append(f"\nBest retriever by Hit Rate@3 then MRR: **{names[best]}**. It is the one `answer()` uses (`data/rag_config.json`).\n")
R.append("Failure analyses (the questions where some retriever places the expected document outside the top 3, worst first):\n")
R.append("\n".join(fails) + "\n")
R.append("## 4. Grounded answers and the similarity-threshold guardrail\n")
R.append("`prompts/rag_answer.txt` has a role (policy assistant), the instruction \"Answer only using the context below. If the answer is not in the context, say you do not know\", the retrieved context and the question. "
         "`app.assistant.answer(question)` retrieves the top 3 with the best retriever, builds that prompt and calls the model (the deterministic stub, which returns the top retrieved policy text verbatim with its id).\n")
R.append(f"Guardrail: if the best dense cosine similarity (1 - Chroma distance) is below the threshold, the assistant returns exactly `{rt.REFUSAL}` and generates nothing. "
         "`data/oos_questions.json` holds 8 questions that no policy answers: 4 near-domain (food-delivery vocabulary, but something the corpus does not contain) and 4 far-domain.\n")
R.append(md_table(sw))
R.append(f"\nChosen threshold: **{chosen:.2f}** (highest combined rate; the lowest threshold wins ties). Behaviour on the out-of-scope questions at that threshold:\n")
R.append(md_table(oos_tbl))
R.append("\nA threshold that is too high refuses real customers who phrased a legitimate question in words the policy does not use, which sends them to a human for no reason. "
         "One that is too low lets near-domain questions through, and the assistant then answers confidently from the nearest policy, which is exactly the wrong-answer failure the guardrail exists to stop. "
         "The best threshold here is the lowest value in the required sweep, so lower values might do even better; I kept to the specified grid. "
         "Note that with a TF-IDF similarity the scores are low in absolute terms and sit close together for near-domain questions, so this guardrail separates far-domain questions much better than near-domain ones.\n")
open("reports/_partD_3_retrieval.md", "w").write("\n".join(R) + "\n")
