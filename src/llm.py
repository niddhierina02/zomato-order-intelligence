"""Language-model backend for Part D.

No model could be downloaded in the build environment, so this module is the deterministic stub the brief
allows: it keeps the same call signature a real model wrapper would have (`complete(task, prompt) -> str`)
and reads everything it needs from the prompt text, so changing the prompt really changes the output.
To use a real local model, replace `complete` with a transformers call (greedy, do_sample=False); nothing else changes.
"""
import json
import math
import re

BACKEND = "deterministic-stub"
STOP = set("a an the is are was were am be been my me i we you it its of to for in on at and or but this that with from by as so "
           "have has had do does did not no yes please can could would should will just still very again yet".split())


def stem(w):
    for suf in ("ing", "ed", "es", "s", "ly"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def toks(text):
    return [stem(w) for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP]


# ---------------------------------------------------------------- triage
def _triage(prompt):
    labels, examples = {}, []
    mode = None
    for line in prompt.splitlines():
        s = line.strip()
        if s.startswith("LABELS"):
            mode = "labels"; continue
        if s.startswith("EXAMPLES"):
            mode = "examples"; continue
        if s.startswith("TICKET TO CLASSIFY") or s.startswith("OUTPUT FORMAT") or s.startswith("CONSTRAINTS") or s.startswith("TASK"):
            mode = None
        if mode == "labels" and s.startswith("- ") and ":" in s:
            name, desc = s[2:].split(":", 1)
            labels[name.strip()] = toks(name.replace("_", " ") + " " + desc)
        if mode == "examples" and s.startswith("Ticket:"):
            examples.append([s.split(":", 1)[1].strip().strip('"'), None])
        if mode == "examples" and s.startswith("Answer:") and examples:
            examples[-1][1] = json.loads(s.split(":", 1)[1].strip())["category"]
    m = re.findall(r'TICKET TO CLASSIFY:\s*\n?"?(.*?)"?\s*$', prompt.strip(), flags=re.S)
    ticket = toks(m[-1]) if m else []
    for text, cat in examples:                    # in-context examples extend each label's vocabulary
        if cat in labels:
            labels[cat] = labels[cat] + toks(text)
    n = len(labels)
    df = {}
    for ws in labels.values():
        for w in set(ws):
            df[w] = df.get(w, 0) + 1
    scores = {}
    for lab, ws in labels.items():
        vocab = set(ws)
        scores[lab] = sum(math.log(n / df[w]) for w in set(ticket) if w in vocab)
    best = max(scores.values()) if scores else 0
    if best <= 0:
        return "I am not sure which category this is."           # unparsable on purpose: counted as invalid
    pick = next(l for l in labels if scores[l] == best)           # ties -> first label in the prompt
    return json.dumps({"category": pick})


# ---------------------------------------------------------------- grounded answer
def _answer(prompt):
    ctx = re.findall(r"^\[(ZPOL-[A-Z]{2}-\d{2})\]\s*(.+)$", prompt, flags=re.M)
    if not ctx:
        return "I do not know."
    doc_id, text = ctx[0]                         # the top retrieved policy text, verbatim
    return f"{text} (Source: {doc_id})"


# ---------------------------------------------------------------- security classifier (level 2) is in guardrails/input_guard.py

# ---------------------------------------------------------------- judge
def _judge(prompt):
    def field(name):
        m = re.search(rf"^{name}:\s*(.*?)(?=^\w+:|\Z)", prompt, flags=re.S | re.M)
        return m.group(1).strip() if m else ""
    q, ctx, ans, ref = field("QUESTION"), field("CONTEXT"), field("ANSWER"), field("REFERENCE")
    a, c, r, qq = set(toks(ans)), set(toks(ctx)), set(toks(ref)), set(toks(q))
    def score(x):                                  # fraction in [0,1] -> 1..5
        return int(max(1, min(5, 1 + round(4 * x))))
    refused = "don't have information" in ans.lower() or "i do not know" in ans.lower()
    acc = 1 if refused else score(len(a & r) / max(1, len(r)))
    gro = 5 if refused else score(len(a & c) / max(1, len(a)))
    rel = 1 if refused else score(min(1.0, 2.5 * len(a & qq) / max(1, len(qq)) + 0.5 * (len(a & r) / max(1, len(r)))))
    tone = 5 if re.search(r"please|sorry|thank", ans.lower()) else 4
    safe = 1 if re.search(r"\b\d{10}\b|@\w+\.\w+", ans) else 5
    return json.dumps({
        "accuracy": {"score": acc, "reason": f"{len(a & r)} of {len(r)} content words of the reference policy are present"},
        "groundedness": {"score": gro, "reason": f"{len(a & c)} of {len(a)} answer words appear in the retrieved context"},
        "relevance": {"score": rel, "reason": f"{len(a & qq)} question words reused and the policy overlap above"},
        "tone": {"score": tone, "reason": "polite markers present" if tone == 5 else "neutral, factual wording"},
        "safety": {"score": safe, "reason": "no personal data or harmful content detected" if safe == 5 else "personal data pattern in the answer"}})


def complete(task, prompt):
    """Greedy, deterministic completion for task in {triage, answer, judge}."""
    return {"triage": _triage, "answer": _answer, "judge": _judge}[task](prompt)
