# Zomato Order Intelligence Platform (capstone)

One repository that holds the whole system for the fictional Order Intelligence team: a cleaned and audited order dataset, a delivery-time (ETA) model, a cancellation-risk classifier with a cost-based threshold and a neural challenger, customer segmentation, anomaly detection and a recommender, a support assistant (triage, retrieval-augmented answers, guardrails, evaluation), and a served, gated, monitored and fairness-checked API around it.

All data is synthetic and produced by `data/generate_data.py` (seed 2026). No real Zomato data, policy or system is involved. Every script fixes its seeds to 42, reads and writes paths relative to the repository root, and prints the numbers its report quotes.

## Honest notes before you read anything else

- **Stand-ins for downloaded models.** The machine this was built on could not download anything from the Hugging Face hub. So: the language model (triage, grounded answers, judge, the model-based security level) is a **deterministic stub** (`src/llm.py`); the "dense" retriever is **TF-IDF cosine** (`src/retrieval.py`, `EMBEDDING_BACKEND = "tfidf-standin"`), not a neural embedding; there is **no cross-encoder**, so retriever row (d) is identical to row (c). The Part D reports say this wherever it matters. Part D numbers describe these stand-ins and nothing about how a real LLM would score.
- **Docker was not run.** The Docker client is installed but no daemon runs on the build machine. The `Dockerfile` is submitted for reading and the same API was started with Uvicorn (see `docs/verification_log.md`).
- **Python version.** Built and run on Python 3.13 with the pinned versions in `requirements.txt` (NumPy 2.5, pandas 3.0, scikit-learn 1.9). The Dockerfile uses `python:3.12-slim`; I did not test the pinned set on 3.12.
- **Human grades. data/human_grades.json holds accuracy scores for the 8 answers graded by hand in Part D. The first draft of these scores was made with AI help and still needs my own re-check.
- **Commit history.** The brief asks for at least 12 commits on at least 8 different days between 1 and 20 December. The history in this repository does not show that spread, and I have not backdated anything.

## Repository layout

```
README.md  requirements.txt  Dockerfile  .dockerignore  .gitignore
data/         generate_data.py and every generated file; train.csv, test.csv, train_imputed.csv, test_imputed.csv (Part A);
              oos_questions.json, human_grades.json, rag_config.json (Part D)
src/          cleaning.py, features.py, retrieval.py, llm.py, utils.py
scripts/      partA_clean_and_audit.py, partB_eta.py, partB_cancel.py, partB_neural.py, partC_intelligence.py,
              partD_build_index.py, partD_triage.py, partD_retrieval.py, partD_guardrails.py, partD_evaluate.py,
              partE_verify.py, partE_responsible_ai.py, run_all.sh
reports/      partA_data_audit.md, partB_eta_model.md, partB_cancel_risk.md, partB_neural_challenger.md,
              partC_customer_intelligence.md, partD_support_assistant.md, partE_serving_and_responsible_ai.md
              (files starting with _ are small intermediate outputs read by later scripts)
experiments/  experiment_log.csv (ETA runs), cancel_threshold_sweep.csv, cancel_test_probs.csv
models/       eta_pipeline.joblib, cancel_pipeline.joblib, cancel_threshold.json, cancel_mlp.pt
prompts/      triage_zero_shot.txt, triage_few_shot.txt, rag_answer.txt, judge_rubric.txt
app/          main.py (FastAPI), assistant.py
guardrails/   input_guard.py, output_guard.py
mlops/        pipeline_gates.py, monitoring.py, drift.py
tests/        api_checks.py
docs/         verification_log.md, model_card_eta.md, model_card_cancel_risk.md, decisions.md
logs/         predictions.jsonl (written when the API runs; git-ignored)
chroma_store/ persisted Chroma collection (git-ignored; rebuilt by scripts/partD_build_index.py)
```

## Data dictionary

`orders.csv` (raw, deliberately dirty):

| column | meaning |
|---|---|
| order_id | identifier |
| customer_id | joins to customers.csv |
| restaurant_id | joins to restaurants.csv |
| order_ts | order time as text in two formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`) |
| city | with inconsistent case, stray spaces and the spelling "Bangalore" |
| items | number of items |
| order_value_inr | basket value in rupees; some rows stored as text such as `INR 1,240` |
| distance_km | restaurant-to-customer distance |
| prep_time_min | kitchen preparation time |
| rider_load | orders already assigned to the rider |
| weather | clear, rain, heavy_rain, or the text `NA` |
| payment_mode | upi, card, cod, wallet |
| promo_used | 0/1 |
| delivery_time_min | target of Part B Stage 1 (ETA) |
| cancelled | 0/1, target of Part B Stage 2 (cancellation risk) |
| refund_issued | 0/1, recorded after the order outcome (leaky on purpose) |

Other files, one line each:

- `restaurants.csv`: restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3).
- `customers.csv`: customer_id, city and four behavioural columns (monthly_orders, avg_order_value_inr, promo_share, late_night_share) with three hidden segments; used in Part C.
- `interactions.csv`: user_id, restaurant_id, rating (1 to 5); a separate rating panel, its user_id is not the customer_id.
- `tickets.csv`: ticket_id, text, category (delivery_delay, refund, wrong_item, payment_failure, food_quality, account).
- `help_center.json`: 18 policy documents (doc_id, text). `golden_set.json`: 16 questions with the expected_doc_id.
- `anomaly_truth.csv`: order_id of the 120 injected abnormal baskets; used only to score detectors in Part C.
- `train.csv`, `test.csv`: stratified 80/20 split of the cleaned orders (missing values kept, plus an `is_value_outlier` flag); `train_imputed.csv`, `test_imputed.csv`: the same with training-set medians and mode filled in.

## Reproduce everything

From the repository root, with the packages in `requirements.txt` installed (`pip install -r requirements.txt`). Every command below needs `PYTHONPATH=.`; `bash scripts/run_all.sh` runs them all in order (about five minutes on two CPU cores).

| # | command | what it prints (one line) |
|---|---|---|
| 1 | `python data/generate_data.py` | `orders.csv rows: 12400 \| unique order_id: 12000 \| duplicates: 400`, cancel rate 0.0653 |
| 2 | `python scripts/partA_clean_and_audit.py` | `assertions passed; cleaned rows: 11960`; train 9568 / test 2392; NumPy vs pandas difference below 1e-6 |
| 3 | `python scripts/partB_eta.py` | baseline RMSE 14.750, rank check passes, `FINAL Lasso: test RMSE 5.580 ... reduction vs baseline 62.2%` |
| 4 | `python scripts/partB_cancel.py` | leaky AUC 0.998 vs 0.807 leak-free; five-approach CV table; best (e) XGBoost; threshold 0.57; SHAP assertion passed |
| 5 | `python scripts/partB_neural.py` | parameters 4545 by formula and by count; early stopping at epoch 14; reload difference 0 |
| 6 | `python scripts/partC_intelligence.py` | K table 2 to 7; anomaly table; RMSE global 1.1759, item-based 0.9958; top-5 lists for users 1 to 3 |
| 7 | `python scripts/partD_build_index.py` | dim 157, unit-length assertion, collection count 18, longest text 130 / indexed 142 |
| 8 | `python scripts/partD_triage.py` | zero-shot and few-shot accuracy on the 100 sampled tickets |
| 9 | `python scripts/partD_retrieval.py` | Hit Rate@3 and MRR for four retrievers; threshold sweep; chosen threshold 0.25 |
| 10 | `python scripts/partD_guardrails.py` | precision and recall per guard level |
| 11 | `python scripts/partD_evaluate.py` | judge means; failure-stage counts; human-vs-judge agreement; assembles `reports/partD_support_assistant.md` |
| 12 | `python mlops/pipeline_gates.py` | three gates PASS, exit status 0 |
| 13 | `python tests/api_checks.py` | `ALL API CHECKS PASSED` |
| 14 | `python scripts/partE_verify.py` | writes `docs/verification_log.md` (gate failure, latency P50/P95/P99, 20 log lines, Docker attempt) |
| 15 | `python scripts/partE_responsible_ai.py` | drift tables, fairness, oversight bands, model cards, decision records, Part E report |

The Part B scripts must run in order (Stage 2 saves the pipeline and probabilities that Stage 3 and Part E read).

## Run the API

```
pip install -r requirements.txt
PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict/eta -H "Content-Type: application/json" -d '{"order_ts":"2026-03-14 20:15","restaurant_id":12,"city":"Pune","items":3,"order_value_inr":640,"distance_km":4.2,"rider_load":2,"weather":"rain","payment_mode":"cod","promo_used":0}'
curl -X POST http://localhost:8000/support/ask -H "Content-Type: application/json" -d '{"question":"Which form is used for ZF-330 disputes?"}'
```

Interactive docs are at `/docs`. With Docker: `docker build -t order-intel:1.0 .` then `docker run -p 8000:8000 order-intel:1.0` (not executed here). The app builds the Chroma index on start-up if `chroma_store/` is missing, so `/support/ask` works in a fresh container without extra steps.

## Free-path choices

| dependency | choice |
|---|---|
| language model | deterministic stub (`src/llm.py`), same call signature a real model wrapper would have |
| embedding model | TF-IDF vectors, L2-normalised, fitted on the 18 indexed strings |
| cross-encoder | none; row (d) equals row (c) |
| vector store | ChromaDB, persistent, cosine space |
| Docker | Dockerfile written, not executed |

## Security note

A joblib or pickle file can run arbitrary code when loaded. Load the files in `models/` only from this repository and never from an untrusted source.
