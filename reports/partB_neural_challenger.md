# Part B, Stage 3: neural-network challenger

## 1. Architecture

`CancelMLP(nn.Module)`: input (34 preprocessed features, from the fitted Stage 2 preprocessing converted to dense arrays) -> Linear(64) -> BatchNorm -> ReLU -> Linear(32) -> BatchNorm -> ReLU -> Linear(1). The output layer has no batch norm and no ReLU; it returns a logit. All three linear layers use He (Kaiming normal) initialisation with zero biases.

Parameter count by formula: (34x64+64) + (64x32+32) + (32x1+1) + batch-norm scale and shift (2x64 + 2x32) = **4545**. `sum(p.numel() for p in model.parameters())` = **4545**. The assertion that they are equal passes.

## 2. Training setup

Loss: `BCEWithLogitsLoss` (the combined sigmoid + BCE version) with `pos_weight` = negatives / positives in the fit part (14.28). Optimiser: Adam, lr 1e-3. 20% of the training set (stratified, seed 42) is held out as validation; the network is fitted on the other 80%. Mini-batches of 256 with shuffling. The loop does the five steps in order (zero_grad, forward, loss, backward, step) and validation runs under `torch.no_grad()` in eval mode. Scheduler: `ReduceLROnPlateau` on validation PR-AUC (factor 0.5, patience 3). Early stopping on validation PR-AUC, patience 8, at most 60 epochs. The preprocessing was fitted on the whole training set in Stage 2, so the scaling statistics have seen the validation rows; this affects only means and standard deviations of the inputs, not labels.

## 3. Epoch log

| epoch | train loss | val PR-AUC | lr |
|---|---|---|---|
| 1 | 1.337744 | 0.154917 | 0.001000 |
| 2 | 1.149989 | 0.201362 | 0.001000 |
| 3 | 1.079492 | 0.241133 | 0.001000 |
| 4 | 1.041366 | 0.250163 | 0.001000 |
| 5 | 1.014399 | 0.254020 | 0.001000 |
| 6 | 0.992383 | 0.264443 | 0.001000 |
| 7 | 0.967459 | 0.257695 | 0.001000 |
| 8 | 0.948230 | 0.257599 | 0.001000 |
| 9 | 0.927280 | 0.252986 | 0.001000 |
| 10 | 0.918362 | 0.248543 | 0.001000 |
| 11 | 0.904457 | 0.251486 | 0.000500 |
| 12 | 0.891417 | 0.247726 | 0.000500 |
| 13 | 0.879017 | 0.248982 | 0.000500 |
| 14 | 0.873940 | 0.242176 | 0.000500 |

Best validation PR-AUC 0.2644 at epoch 6. Early stopping triggered after epoch 14 (patience of 8 ran out). The learning-rate column shows the scheduler halving the rate when validation PR-AUC stalled.

## 4. Checkpoint

Best weights saved with `torch.save(model.state_dict(), "models/cancel_mlp.pt")` and loaded into a freshly built `CancelMLP`; the largest absolute difference in validation logits is 0.00e+00, under the 1e-6 limit (asserted).

## 5. Comparison on the test set

Both thresholds follow the Stage 2 rule (lowest cost on out-of-fold or validation predictions, never on test): the tree model uses 0.57 from out-of-fold predictions, the MLP uses 0.62 from its validation holdout. Cost is INR per 1,000 orders.

| model | threshold | pr_auc | recall | precision | cost |
|---|---|---|---|---|---|
| Stage 2: (e) XGBoost, scale_pos_weight | 0.5700 | 0.3216 | 0.6178 | 0.2086 | 5317.7258 |
| PyTorch MLP | 0.6200 | 0.2526 | 0.5796 | 0.1924 | 5706.5217 |

## 6. Recommendation

The tree model is as good or better: precision-recall AUC 0.322 against 0.253 for the MLP, and a cost of INR 5318 against 5707 per 1,000 orders (tree model is cheaper). Accuracy gives no reason to switch. The tree model is also easier to explain, since SHAP values are exact and fast for trees, and it is cheaper to run: no PyTorch dependency in the container, smaller image, lower latency. I recommend serving the Stage 2 tree model and keeping the MLP only as a benchmark.

