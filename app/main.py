"""FastAPI service: ETA, cancellation risk and the support assistant behind one API.
Run: uvicorn app.main:app --host 0.0.0.0 --port 8000   (from the repository root)"""
import json
import math
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from app.assistant import answer, rag_config
from guardrails.input_guard import check_input
from guardrails.output_guard import sanitize
from mlops.monitoring import METRICS
from src.features import CAT_FEATURES, EXCLUDED, MODEL_FEATURES, NUM_FEATURES
from src.retrieval import REFUSAL
from src.utils import sha256_file

ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = ROOT / "logs" / "predictions.jsonl"
STATE = {}


class OrderRequest(BaseModel):
    """Order-time inputs. Only fields known when the order is placed; no target and no post-order columns."""
    order_ts: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$", examples=["2026-03-14 20:15"])
    restaurant_id: int = Field(..., ge=1, le=240)
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(..., ge=1, le=60)
    order_value_inr: float = Field(..., gt=0, le=100000)
    distance_km: float = Field(..., gt=0, le=50)
    rider_load: int = Field(..., ge=0, le=20)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(..., ge=0, le=1)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)


@asynccontextmanager
async def lifespan(app):
    STATE["eta"] = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    STATE["cancel"] = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    STATE["threshold"] = json.load(open(ROOT / "models" / "cancel_threshold.json"))
    STATE["eta_version"] = "eta-1.0.0+" + sha256_file(ROOT / "models" / "eta_pipeline.joblib")[:8]
    STATE["cancel_version"] = "cancel-1.0.0+" + sha256_file(ROOT / "models" / "cancel_pipeline.joblib")[:8]
    m = ROOT / "reports" / "_eta_metrics.json"
    meta = json.load(open(m)) if m.exists() else {}
    STATE["band_std"] = {b["band"]: b["res_std"] for b in meta.get("by_band", [])}
    STATE["eta_name"] = f'{meta.get("final_model", "ETA")} pipeline'
    LOG_PATH.parent.mkdir(exist_ok=True)
    from src.retrieval import get_collection
    get_collection()                       # opens (or, in a fresh container, builds) the Chroma index
    yield


app = FastAPI(title="Order Intelligence API", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def count_errors(request: Request, call_next):
    resp = await call_next(request)
    if resp.status_code >= 400:
        METRICS.record_error()
    return resp


def log_prediction(endpoint, version, prediction, confidence, t0, flagged=None):
    """One JSON line per prediction. Never the request body, ids or any personal data."""
    latency = (time.perf_counter() - t0) * 1000
    METRICS.record_prediction(latency, flagged)
    line = {"timestamp": datetime.now(timezone.utc).isoformat(), "model_version": version, "endpoint": endpoint,
            "prediction": prediction, "confidence": confidence, "latency_ms": round(latency, 3)}
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(line) + "\n")


def to_frame(o: OrderRequest):
    return pd.DataFrame([o.model_dump()])


def eta_confidence(distance_km):
    """P(|error| <= 10 min) assuming normal errors with the residual std of the matching distance band (Stage 1)."""
    stds = STATE.get("band_std") or {}
    if not stds:
        return None
    key = "short (<=2 km)" if distance_km <= 2 else ("medium (2-5 km)" if distance_km <= 5 else "long (>5 km)")
    s = stds.get(key)
    return round(math.erf(10 / (s * math.sqrt(2))), 4) if s else None


@app.get("/")
def root():
    return {"message": "Welcome to the Order Intelligence API: ETA, cancellation risk and support assistant."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {"models": {"eta": {"name": STATE["eta_name"], "version": STATE["eta_version"]},
                       "cancel_risk": {"name": STATE["threshold"]["model"], "version": STATE["cancel_version"],
                                       "threshold": STATE["threshold"]["threshold"]},
                       "support_assistant": {"retriever": rag_config()["retriever"], "similarity_threshold": rag_config()["threshold"]}},
            "features": {"numeric": NUM_FEATURES, "categorical": CAT_FEATURES, "all": MODEL_FEATURES},
            "excluded_columns": EXCLUDED}


@app.get("/metrics")
def metrics():
    return METRICS.snapshot()


@app.post("/predict/eta")
def predict_eta(o: OrderRequest):
    t0 = time.perf_counter()
    eta = float(STATE["eta"].predict(to_frame(o))[0])
    conf = eta_confidence(o.distance_km)
    log_prediction("/predict/eta", STATE["eta_version"], round(eta, 3), conf, t0)
    return {"eta_minutes": eta, "model_version": STATE["eta_version"]}


@app.post("/predict/cancel-risk")
def predict_cancel(o: OrderRequest):
    t0 = time.perf_counter()
    p = float(STATE["cancel"].predict_proba(to_frame(o))[0, 1])
    thr = STATE["threshold"]["threshold"]
    flag = int(p >= thr)
    log_prediction("/predict/cancel-risk", STATE["cancel_version"], flag, round(max(p, 1 - p), 4), t0, flagged=flag)
    return {"cancel_probability": p, "flag": flag, "threshold": thr, "model_version": STATE["cancel_version"]}


@app.post("/support/ask")
def support_ask(q: AskRequest):
    t0 = time.perf_counter()
    gi = check_input(q.question)
    decisions = {"harm": gi["harm"]["category"], "harm_action": gi["harm"]["action"],
                 "injection_level1": gi["injection"]["level1"], "injection_level2": gi["injection"]["level2"],
                 "injection_blocked": gi["injection"]["blocked"]}
    if gi["harm"]["action"] != "allow":
        text, refused, sources, top = gi["harm"]["message"], True, [], None
    elif gi["injection"]["blocked"]:
        text, refused, sources, top = "I can't help with that request. Please ask about your order or our policies.", True, [], None
    else:
        r = answer(q.question)
        clean, actions = sanitize(r["answer"])
        text, refused, sources, top = clean, r["refused"], r["sources"], r["top_similarity"]
        decisions.update(similarity_threshold=r["threshold"], top_similarity=round(top, 4), output_guard_actions=actions)
    decisions["refused"] = refused
    log_prediction("/support/ask", "assistant-1.0.0", "refused" if refused else "answered", top, t0)
    return {"answer": text, "refused": refused, "sources": sources, "guardrails": decisions}
