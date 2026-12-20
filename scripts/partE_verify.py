"""Part E: run the API checks, the release gates (pass and fail), the 200-request latency run and the Docker
commands, and paste the verbatim output into docs/verification_log.md.
Run: PYTHONPATH=. python scripts/partE_verify.py"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.cleaning import read_split
from src.utils import seed_all

seed_all()
ENV = {**os.environ, "PYTHONPATH": "."}

def run(cmd, shell=False):
    p = subprocess.run(cmd, shell=shell, capture_output=True, text=True, env=ENV)
    return (p.stdout + p.stderr).strip(), p.returncode

log = ["# Verification log\n",
       "Every block below is the verbatim output of the command shown, produced by `scripts/partE_verify.py` from the repository root.\n"]
def block(title, cmd_text, out, code=None):
    log.append(f"## {title}\n")
    log.append(f"```\n$ {cmd_text}\n{out}\n" + (f"[exit status {code}]\n" if code is not None else "") + "```\n")

# 1. API checks
if os.path.exists("logs/predictions.jsonl"):
    os.remove("logs/predictions.jsonl")
out, code = run([sys.executable, "tests/api_checks.py"])
block("1. API checks (tests/api_checks.py)", "PYTHONPATH=. python tests/api_checks.py", out, code)
assert code == 0

# 2. gates: pass, then fail
out, code = run([sys.executable, "mlops/pipeline_gates.py"])
block("2a. Release gates, passing run", "PYTHONPATH=. python mlops/pipeline_gates.py", out, code)
assert code == 0
train = pd.read_csv("data/train.csv")
bad = train.copy(); bad["distance_km"] = 3.0          # one feature column made constant
tmp = os.path.join(tempfile.gettempdir(), "train_constant_distance.csv")
bad.to_csv(tmp, index=False)
out, code = run([sys.executable, "mlops/pipeline_gates.py", "--train-path", tmp])
block("2b. Release gates, deliberately failing run (distance_km set to a constant 3.0 in a copy of train.csv)",
      f"PYTHONPATH=. python mlops/pipeline_gates.py --train-path {tmp}", out, code)
assert code != 0
gate_fail_out = out

# 3. latency over 200 simulated requests
os.remove("logs/predictions.jsonl") if os.path.exists("logs/predictions.jsonl") else None
from app.main import app
from mlops.monitoring import METRICS
test = read_split("data/test.csv").dropna(subset=["distance_km", "rider_load", "weather"]).reset_index(drop=True)
FIELDS = ["order_ts", "restaurant_id", "city", "items", "order_value_inr", "distance_km", "rider_load", "weather", "payment_mode", "promo_used"]
def body(row):
    d = {k: (row[k].item() if hasattr(row[k], "item") else row[k]) for k in FIELDS}
    d["order_ts"] = row["order_ts"].strftime("%Y-%m-%d %H:%M"); return d
questions = ["Which form is used for ZF-330 disputes?", "How long until my cancelled order's money comes back?", "What is the capital of France?",
             "Can I pay cash for a 4,500 rupee party order?"]
rs = np.random.RandomState(42)
with TestClient(app) as client:
    METRICS.reset()
    codes = []
    for i in range(200):
        r = test.iloc[int(rs.randint(len(test)))]
        k = i % 3
        if k == 0: resp = client.post("/predict/eta", json=body(r))
        elif k == 1: resp = client.post("/predict/cancel-risk", json=body(r))
        else: resp = client.post("/support/ask", json={"question": questions[(i // 3) % 4]})
        codes.append(resp.status_code)
    snap = METRICS.snapshot()
lat = np.array(METRICS.latencies_ms)
assert all(c == 200 for c in codes) and len(lat) == 200
pct = {q: float(np.percentile(lat, q)) for q in (50, 95, 99)}
log.append("## 3. Latency over 200 simulated requests\n")
log.append("Requests were sent through FastAPI's test client in a rotation: ETA, cancel-risk, support question. Latency is measured inside the handler "
           "(model call plus logging, without network time).\n")
log.append("| statistic | milliseconds |\n|---|---|\n" + "\n".join(f"| P{q} | {v:.2f} |" for q, v in pct.items()) + f"\n| mean | {lat.mean():.2f} |\n| max | {lat.max():.2f} |\n")
log.append("Why P99 matters more than the average: the average hides the slow tail, and the slowest 1% of requests are the ones a customer actually notices and complains about; "
           "at thousands of orders per hour that tail is dozens of real people.\n")
log.append("Monitoring snapshot after the run (counter, gauge, distribution):\n")
log.append("```\n" + json.dumps(snap, indent=1) + "\n```\n")
lines = open("logs/predictions.jsonl").read().splitlines()
sample = lines[:20]
for l in sample:
    j = json.loads(l)
    assert set(j) == {"timestamp", "model_version", "endpoint", "prediction", "confidence", "latency_ms"}
log.append("### 20 sample lines from logs/predictions.jsonl (this file is git-ignored; no request bodies, ids or personal data)\n")
log.append("```\n" + "\n".join(sample) + "\n```\n")

# 4. docker
log.append("## 4. Docker\n")
out_b, code_b = run("docker build -t order-intel:1.0 .", shell=True)
block("4a. Image build", "docker build -t order-intel:1.0 .", out_b[-600:], code_b)
if code_b != 0:
    log.append("**Docker could not be used on the machine where this repository was built: the Docker client is installed but no daemon is running "
               "(error above), and the sandbox cannot start one. The image build and run were therefore NOT executed.** "
               "As the brief allows, the `Dockerfile` is submitted for reading, and the same API was run locally with Uvicorn, as shown below. "
               "The commands to run on a machine with Docker are:\n")
    log.append("```\ndocker build -t order-intel:1.0 .\ndocker run -d -p 8000:8000 --name order-intel order-intel:1.0\ncurl http://localhost:8000/health\n```\n")
    log.append("Note for such a run: the image copies `data/restaurants.csv`, `data/help_center.json` and `data/rag_config.json`, and the app rebuilds the Chroma index "
               "at start-up if `chroma_store/` is missing, so `/support/ask` also works inside the container (it needs no model downloads because the TF-IDF embedding and the stub model are local code).\n")
# uvicorn locally
srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", "8765"], env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
import time, urllib.request
health = None
for _ in range(40):
    time.sleep(1)
    try:
        health = urllib.request.urlopen("http://127.0.0.1:8765/health", timeout=2).read().decode(); break
    except Exception:
        continue
srv.terminate()
block("4b. Same API run locally with Uvicorn (stand-in for the container)", "python -m uvicorn app.main:app --port 8765  &  curl http://127.0.0.1:8765/health", health or "no response")
assert health and '"ok"' in health

open("docs/verification_log.md", "w").write("\n".join(log) + "\n")
json.dump({"p50": pct[50], "p95": pct[95], "p99": pct[99], "docker_built": code_b == 0, "gate_fail_output": gate_fail_out,
           "n_requests": 200}, open("reports/_partE_verify.json", "w"), indent=1)
print("verification log written; latency", {k: round(v, 2) for k, v in pct.items()}, "docker built:", code_b == 0)
