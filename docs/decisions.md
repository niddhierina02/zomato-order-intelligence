# Decision records and risk register

## DR-1: exclude the measured prep time, keep the rider load
**Context.** `prep_time_min` is the kitchen's actual time for this order; `rider_load` is how many orders the rider already has. Both help predict delivery time.
**Decision.** Exclude `prep_time_min` from every model and use the restaurant's average prep time instead; keep `rider_load`.
**Consequence.** ETA error is higher than it would be with the measured prep time (it is not known when the estimate is shown), but there is no leakage. If the platform shows the estimate before a rider is matched, `rider_load` must be dropped too and the models retrained. `prep_time_min` is still monitored for drift as a data input.

## DR-2: choose the ETA model by cross-validated RMSE, which picked a regularised linear model
**Context.** Linear, regularised, KNN, random forest and XGBoost models were compared on the same folds. The best linear-family model reached CV RMSE 5.414; the best XGBoost run reached 5.504.
**Decision.** Serve `Lasso`, chosen by lowest mean CV RMSE, never by the test set.
**Consequence.** The data-generating process is close to additive, so a simple model is as good as boosted trees, is a few KB, trains in seconds and is trivial to audit. The difference to the linear alternatives is far smaller than the fold-to-fold spread, so the specific linear variant is not a strong claim.

## DR-3: pick the cancellation threshold by cost, not 0.5
**Context.** A missed cancellation costs INR 120 and a needless call INR 15; only about 1 order in 15 cancels.
**Decision.** Choose the threshold (0.57) that minimises expected cost on out-of-fold training predictions and fix it before touching the test set.
**Consequence.** On the test set the cost is INR 5318 per 1,000 orders at 0.57 against INR 5500 at 0.5; flagging nothing would cost about INR 7,900. The saving is real but modest because the model's precision is low. The threshold must be re-derived if the two costs change.

## DR-4: serve the tree model, keep the neural network as a benchmark
**Context.** The MLP reached test PR-AUC 0.253 against 0.322 for the tree model, at a higher cost per 1,000 orders.
**Decision.** Serve the XGBoost pipeline.
**Consequence.** Exact, fast SHAP explanations and no PyTorch in the serving image.

## DR-5: local fallbacks for the language model, the embeddings and the cross-encoder
**Context.** The build environment could not download Hugging Face models.
**Decision.** Use the deterministic stub (triage, answers, judge, security level 2), TF-IDF vectors for dense retrieval, and report the re-ranker row as identical to hybrid, as the brief allows.
**Consequence.** All Part D numbers describe these stand-ins. They show the pipeline and the evaluation method working, but they say nothing reliable about how a real LLM or embedding model would score. Swapping in real models means replacing `src/llm.py` and the `Embedder` class and re-running the Part D scripts.

## Risk register
| risk | likelihood | impact | mitigation |
|---|---|---|---|
| Training-serving skew | low | high | `build_features` is the first step of both pickled pipelines; API-versus-offline equality is tested to 1e-9 |
| Data drift (for example distance or weather mix changes) | medium | high | KS and PSI per feature; retraining rule below; shifted-data test shows the check fires |
| Leakage re-introduced by a new column | medium | high | leakage register, data-quality gate, review of every new feature for order-time availability |
| Prompt injection or data extraction through the assistant | medium | medium | two-level input guard, similarity-threshold refusal, output guard; assistant has no tools or secrets |
| Wrong policy answer (retrieval miss) | medium | medium | refuse when similarity is low; log top similarity; periodic review of the failure table |
| Unsafe model file loaded | low | high | load only files built by the pipeline; hashes recorded in the reports |
| Unfair burden on a city or payment type | low-medium | medium | fairness table by city; flag is a low-cost action; human review for the high band |
| Personal data in logs or tickets | low | high | logs contain no request bodies or ids; output guard masks PII |
