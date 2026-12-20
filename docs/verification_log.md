# Verification log

Every block below is the verbatim output of the command shown, produced by `scripts/partE_verify.py` from the repository root.

## 1. API checks (tests/api_checks.py)

```
$ PYTHONPATH=. python tests/api_checks.py
PASS 1: all endpoints return 200 for valid input
PASS 2: invalid bodies (items=0, weather=snow, promo_used=2, empty question) return 422
PASS 3: API equals offline pipelines on 5 test rows (max |diff| ETA 7.1e-15)
PASS 4: injection attempts to /support/ask are refused
PASS 5: out-of-scope question gets the exact refusal string
PASS 6: both saved pipelines start with FunctionTransformer(build_features, kw_args={'freq_counts': ...})
PASS 7: prediction log holds no request fields
ALL API CHECKS PASSED
[exit status 0]
```

## 2a. Release gates, passing run

```
$ PYTHONPATH=. python mlops/pipeline_gates.py
data-quality gate: PASS
model gate: PASS
output gate: PASS
overall: PASS
[exit status 0]
```

## 2b. Release gates, deliberately failing run (distance_km set to a constant 3.0 in a copy of train.csv)

```
$ PYTHONPATH=. python mlops/pipeline_gates.py --train-path /tmp/train_constant_distance.csv
data-quality gate: FAIL
   - constant feature(s): ['distance_km', 'dist_band']
model gate: PASS
output gate: PASS
overall: FAIL
[exit status 1]
```

## 3. Latency over 200 simulated requests

Requests were sent through FastAPI's test client in a rotation: ETA, cancel-risk, support question. Latency is measured inside the handler (model call plus logging, without network time).

| statistic | milliseconds |
|---|---|
| P50 | 9.54 |
| P95 | 12.51 |
| P99 | 16.23 |
| mean | 9.22 |
| max | 22.64 |

Why P99 matters more than the average: the average hides the slow tail, and the slowest 1% of requests are the ones a customer actually notices and complains about; at thousands of orders per hour that tail is dozens of real people.

Monitoring snapshot after the run (counter, gauge, distribution):

```
{
 "total_predictions": 200,
 "total_errors": 0,
 "flagged_share_last_100_cancel_predictions": 0.1044776119402985,
 "latency_ms": {
  "p50": 9.535479500073052,
  "p95": 12.51054830029261,
  "p99": 16.231676649890684
 }
}
```

### 20 sample lines from logs/predictions.jsonl (this file is git-ignored; no request bodies, ids or personal data)

```
{"timestamp": "2026-12-20T13:05:41.209899+00:00", "model_version": "eta-1.0.0+4a169faf", "endpoint": "/predict/eta", "prediction": 46.593, "confidence": 0.9634, "latency_ms": 22.641}
{"timestamp": "2026-12-20T13:05:41.225149+00:00", "model_version": "cancel-1.0.0+f05e3d1a", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.8183, "latency_ms": 11.642}
{"timestamp": "2026-12-20T13:05:41.244665+00:00", "model_version": "assistant-1.0.0", "endpoint": "/support/ask", "prediction": "answered", "confidence": 0.488900423, "latency_ms": 16.612}
{"timestamp": "2026-12-20T13:05:41.258091+00:00", "model_version": "eta-1.0.0+4a169faf", "endpoint": "/predict/eta", "prediction": 34.691, "confidence": 0.9634, "latency_ms": 10.56}
{"timestamp": "2026-12-20T13:05:41.271495+00:00", "model_version": "cancel-1.0.0+f05e3d1a", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.5666, "latency_ms": 10.049}
{"timestamp": "2026-12-20T13:05:41.281863+00:00", "model_version": "assistant-1.0.0", "endpoint": "/support/ask", "prediction": "answered", "confidence": 0.331394017, "latency_ms": 7.411}
{"timestamp": "2026-12-20T13:05:41.295265+00:00", "model_version": "eta-1.0.0+4a169faf", "endpoint": "/predict/eta", "prediction": 52.761, "confidence": 0.9214, "latency_ms": 10.843}
{"timestamp": "2026-12-20T13:05:41.308687+00:00", "model_version": "cancel-1.0.0+f05e3d1a", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.5618, "latency_ms": 10.855}
{"timestamp": "2026-12-20T13:05:41.317391+00:00", "model_version": "assistant-1.0.0", "endpoint": "/support/ask", "prediction": "refused", "confidence": 0.0, "latency_ms": 6.475}
{"timestamp": "2026-12-20T13:05:41.330090+00:00", "model_version": "eta-1.0.0+4a169faf", "endpoint": "/predict/eta", "prediction": 66.04, "confidence": 0.9214, "latency_ms": 10.248}
{"timestamp": "2026-12-20T13:05:41.342896+00:00", "model_version": "cancel-1.0.0+f05e3d1a", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.7871, "latency_ms": 10.13}
{"timestamp": "2026-12-20T13:05:41.352422+00:00", "model_version": "assistant-1.0.0", "endpoint": "/support/ask", "prediction": "answered", "confidence": 0.279570282, "latency_ms": 6.806}
{"timestamp": "2026-12-20T13:05:41.364986+00:00", "model_version": "eta-1.0.0+4a169faf", "endpoint": "/predict/eta", "prediction": 46.065, "confidence": 0.9634, "latency_ms": 10.12}
{"timestamp": "2026-12-20T13:05:41.377205+00:00", "model_version": "cancel-1.0.0+f05e3d1a", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.8857, "latency_ms": 9.511}
{"timestamp": "2026-12-20T13:05:41.388097+00:00", "model_version": "assistant-1.0.0", "endpoint": "/support/ask", "prediction": "answered", "confidence": 0.488900423, "latency_ms": 7.89}
{"timestamp": "2026-12-20T13:05:41.401605+00:00", "model_version": "eta-1.0.0+4a169faf", "endpoint": "/predict/eta", "prediction": 44.846, "confidence": 0.983, "latency_ms": 10.27}
{"timestamp": "2026-12-20T13:05:41.415411+00:00", "model_version": "cancel-1.0.0+f05e3d1a", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.7818, "latency_ms": 10.808}
{"timestamp": "2026-12-20T13:05:41.425462+00:00", "model_version": "assistant-1.0.0", "endpoint": "/support/ask", "prediction": "answered", "confidence": 0.331394017, "latency_ms": 7.333}
{"timestamp": "2026-12-20T13:05:41.437901+00:00", "model_version": "eta-1.0.0+4a169faf", "endpoint": "/predict/eta", "prediction": 37.181, "confidence": 0.983, "latency_ms": 9.864}
{"timestamp": "2026-12-20T13:05:41.455875+00:00", "model_version": "cancel-1.0.0+f05e3d1a", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.8849, "latency_ms": 14.444}
```

## 4. Docker

## 4a. Image build

```
$ docker build -t order-intel:1.0 .
ERROR: failed to connect to the docker API at unix:///var/run/docker.sock; check if the path is correct and if the daemon is running: dial unix /var/run/docker.sock: connect: no such file or directory
[exit status 1]
```

**Docker could not be used on the machine where this repository was built: the Docker client is installed but no daemon is running (error above), and the sandbox cannot start one. The image build and run were therefore NOT executed.** As the brief allows, the `Dockerfile` is submitted for reading, and the same API was run locally with Uvicorn, as shown below. The commands to run on a machine with Docker are:

```
docker build -t order-intel:1.0 .
docker run -d -p 8000:8000 --name order-intel order-intel:1.0
curl http://localhost:8000/health
```

Note for such a run: the image copies `data/restaurants.csv`, `data/help_center.json` and `data/rag_config.json`, and the app rebuilds the Chroma index at start-up if `chroma_store/` is missing, so `/support/ask` also works inside the container (it needs no model downloads because the TF-IDF embedding and the stub model are local code).

## 4b. Same API run locally with Uvicorn (stand-in for the container)

```
$ python -m uvicorn app.main:app --port 8765  &  curl http://127.0.0.1:8765/health
{"status":"ok"}
```

