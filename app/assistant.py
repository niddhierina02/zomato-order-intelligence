"""Support-assistant functions used by the Part D scripts and by the API."""
import json
from pathlib import Path

from src import llm
from src.retrieval import REFUSAL, dense_search, doc_text, retrieve

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]


def load_prompt(name):
    return (ROOT / "prompts" / name).read_text()


def classify_ticket(text, prompt):
    """Run the triage prompt greedily and validate the output. Returns (label, valid).
    Anything that is not JSON with one of the six labels is invalid and the label is None."""
    rendered = prompt.replace("{ticket}", text.replace('"', "'"))
    raw = llm.complete("triage", rendered)
    try:
        label = json.loads(raw)["category"]
    except (ValueError, KeyError, TypeError):
        return None, False
    return (label, True) if label in LABELS else (None, False)


def rag_config():
    p = ROOT / "data" / "rag_config.json"
    return json.load(open(p)) if p.exists() else {"retriever": "hybrid", "threshold": 0.30}


def answer(question, retriever=None, threshold=None):
    """Retrieve, apply the similarity guardrail, build the augmented prompt and generate."""
    cfg = rag_config()
    retriever = retriever or cfg["retriever"]
    threshold = cfg["threshold"] if threshold is None else threshold
    top = dense_search(question, 1)
    top_sim = top[0][1] if top else 0.0
    ids = retrieve(question, retriever, 3)
    out = {"question": question, "top_similarity": top_sim, "retriever": retriever, "threshold": threshold, "sources": ids}
    if top_sim < threshold or not ids:
        out.update(answer=REFUSAL, refused=True, sources=[], context="")
        return out
    context = "\n".join(f"[{i}] {doc_text(i)}" for i in ids)
    prompt = load_prompt("rag_answer.txt").replace("{context}", context).replace("{question}", question)
    out.update(answer=llm.complete("answer", prompt), refused=False, context=context)
    return out
