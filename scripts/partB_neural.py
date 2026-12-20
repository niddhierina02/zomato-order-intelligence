"""Part B, Stage 3: neural-network challenger for cancellation risk.
Run: PYTHONPATH=. python scripts/partB_neural.py"""
import copy
import json

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.cleaning import read_split
from src.utils import md_table, seed_all

seed_all(42)
torch.set_num_threads(2)
COST_FN, COST_FP = 120, 15
train, test = read_split("data/train.csv"), read_split("data/test.csv")
y_tr, y_te = train["cancelled"].to_numpy().astype(np.float32), test["cancelled"].to_numpy().astype(np.float32)

# same fitted preprocessing as Stage 2 (features + prep of the saved pipeline)
stage2 = joblib.load("models/cancel_pipeline.joblib")
prep = stage2[:-1]
Xtr = np.asarray(prep.transform(train), dtype=np.float32)
Xte = np.asarray(prep.transform(test), dtype=np.float32)
d_in = Xtr.shape[1]
Xa, Xv, ya, yv = train_test_split(Xtr, y_tr, test_size=0.2, random_state=42, stratify=y_tr)
print(f"inputs {d_in}; fit rows {len(Xa)}, validation rows {len(Xv)}")


class CancelMLP(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.fc1, self.bn1 = nn.Linear(d_in, 64), nn.BatchNorm1d(64)
        self.fc2, self.bn2 = nn.Linear(64, 32), nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)
        self.act = nn.ReLU()
        for m in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")   # He initialisation
            nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.act(self.bn1(self.fc1(x)))     # linear -> batch norm -> ReLU
        x = self.act(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(1)           # raw logit; no BN, no ReLU on the output layer


model = CancelMLP(d_in)
formula = (d_in * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1) + 2 * 64 + 2 * 32
counted = sum(p.numel() for p in model.parameters())
assert formula == counted
print(f"parameters by formula {formula} == sum(p.numel()) {counted}")

pos_w = torch.tensor((ya == 0).sum() / (ya == 1).sum(), dtype=torch.float32)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
g = torch.Generator().manual_seed(42)
loader = DataLoader(TensorDataset(torch.from_numpy(Xa), torch.from_numpy(ya)), batch_size=256, shuffle=True, generator=g)
Xv_t = torch.from_numpy(Xv)

def predict_logits(m, X):
    m.eval()
    with torch.no_grad():
        return m(X).numpy()

best_ap, best_state, best_epoch, wait, rows = -1, None, 0, 0, []
for epoch in range(1, 61):
    model.train()
    tot = 0.0
    for xb, yb in loader:
        opt.zero_grad()                 # 1 zero the gradients
        logits = model(xb)              # 2 forward pass
        loss = criterion(logits, yb)    # 3 loss
        loss.backward()                 # 4 backward pass
        opt.step()                      # 5 optimiser step
        tot += loss.item() * len(xb)
    ap = average_precision_score(yv, predict_logits(model, Xv_t))
    lr_now = opt.param_groups[0]["lr"]
    rows.append({"epoch": epoch, "train loss": tot / len(Xa), "val PR-AUC": ap, "lr": lr_now})
    sched.step(ap)
    if ap > best_ap + 1e-6:
        best_ap, best_epoch, wait = ap, epoch, 0
        best_state = copy.deepcopy(model.state_dict())
        torch.save(best_state, "models/cancel_mlp.pt")
    else:
        wait += 1
        if wait >= 8:
            break
stopped = epoch
print(f"stopped at epoch {stopped}; best epoch {best_epoch}, best val PR-AUC {best_ap:.4f}")

model.load_state_dict(best_state)
fresh = CancelMLP(d_in)
fresh.load_state_dict(torch.load("models/cancel_mlp.pt"))
diff = np.abs(predict_logits(model, Xv_t) - predict_logits(fresh, Xv_t)).max()
assert diff < 1e-6
print(f"checkpoint reload max logit difference {diff:.2e}")

# threshold chosen on the validation holdout (never on test)
pv = 1 / (1 + np.exp(-predict_logits(fresh, Xv_t)))
def cost(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return (COST_FN * fn + COST_FP * fp) / len(y) * 1000
ths = np.round(np.arange(0.05, 0.9501, 0.01), 2)
thr = float(ths[int(np.argmin([cost(yv, (pv >= t).astype(int)) for t in ths]))])
pt = 1 / (1 + np.exp(-predict_logits(fresh, torch.from_numpy(Xte))))
pred = (pt >= thr).astype(int)
mlp = dict(model="PyTorch MLP", pr_auc=average_precision_score(y_te, pt), recall=recall_score(y_te, pred),
           precision=precision_score(y_te, pred, zero_division=0), cost=cost(y_te, pred), threshold=thr)
s2 = json.load(open("reports/_cancel_metrics.json"))
t = s2["test_table"][0]
xgb = dict(model=f"Stage 2: {s2['best']}", pr_auc=s2["test_pr_auc"], recall=t["recall"], precision=t["precision"],
           cost=t["cost_per_1000"], threshold=s2["threshold"])
cmp = pd.DataFrame([xgb, mlp])
print(cmp.to_string(index=False))
json.dump({"mlp": mlp, "stage2": xgb, "params": counted, "stopped_epoch": stopped}, open("reports/_mlp_metrics.json", "w"), indent=1, default=float)

better_ap = "MLP" if mlp["pr_auc"] > xgb["pr_auc"] else "tree model"
cheaper = "MLP" if mlp["cost"] < xgb["cost"] else "tree model"
if mlp["pr_auc"] > xgb["pr_auc"] and mlp["cost"] < xgb["cost"]:
    rec = (f"The MLP is slightly ahead on both precision-recall AUC ({mlp['pr_auc']:.3f} vs {xgb['pr_auc']:.3f}) and cost "
           f"(INR {mlp['cost']:.0f} vs {xgb['cost']:.0f} per 1,000 orders), but the margin is small next to the fold-to-fold noise seen in Stage 2. "
           "I would still serve the tree model: SHAP explanations are exact and cheap, it needs no PyTorch in the container, and it scores a batch faster. "
           "I would revisit the MLP if the gap grew with more data.")
else:
    rec = (f"The tree model is as good or better: precision-recall AUC {xgb['pr_auc']:.3f} against {mlp['pr_auc']:.3f} for the MLP, and a cost of "
           f"INR {xgb['cost']:.0f} against {mlp['cost']:.0f} per 1,000 orders ({cheaper} is cheaper). Accuracy gives no reason to switch. "
           "The tree model is also easier to explain, since SHAP values are exact and fast for trees, and it is cheaper to run: no PyTorch dependency "
           "in the container, smaller image, lower latency. I recommend serving the Stage 2 tree model and keeping the MLP only as a benchmark.")
assert len(rec.split()) <= 150, len(rec.split())

R = ["# Part B, Stage 3: neural-network challenger\n"]
R.append("## 1. Architecture\n")
R.append(f"`CancelMLP(nn.Module)`: input ({d_in} preprocessed features, from the fitted Stage 2 preprocessing converted to dense arrays) -> Linear(64) -> BatchNorm -> ReLU -> Linear(32) -> BatchNorm -> ReLU -> Linear(1). "
         "The output layer has no batch norm and no ReLU; it returns a logit. All three linear layers use He (Kaiming normal) initialisation with zero biases.\n")
R.append(f"Parameter count by formula: ({d_in}x64+64) + (64x32+32) + (32x1+1) + batch-norm scale and shift (2x64 + 2x32) = **{formula}**. "
         f"`sum(p.numel() for p in model.parameters())` = **{counted}**. The assertion that they are equal passes.\n")
R.append("## 2. Training setup\n")
R.append("Loss: `BCEWithLogitsLoss` (the combined sigmoid + BCE version) with `pos_weight` = negatives / positives in the fit part "
         f"({float(pos_w):.2f}). Optimiser: Adam, lr 1e-3. 20% of the training set (stratified, seed 42) is held out as validation; the network is fitted on the other 80%. "
         "Mini-batches of 256 with shuffling. The loop does the five steps in order (zero_grad, forward, loss, backward, step) and validation runs under `torch.no_grad()` in eval mode. "
         "Scheduler: `ReduceLROnPlateau` on validation PR-AUC (factor 0.5, patience 3). Early stopping on validation PR-AUC, patience 8, at most 60 epochs. "
         "The preprocessing was fitted on the whole training set in Stage 2, so the scaling statistics have seen the validation rows; this affects only means and standard deviations of the inputs, not labels.\n")
R.append("## 3. Epoch log\n")
R.append(md_table(pd.DataFrame(rows), "{:.6f}"))
R.append(f"\nBest validation PR-AUC {best_ap:.4f} at epoch {best_epoch}. Early stopping triggered after epoch {stopped} "
         f"({'patience of 8 ran out' if stopped < 60 else 'the 60-epoch cap was reached'}). The learning-rate column shows the scheduler halving the rate when validation PR-AUC stalled.\n")
R.append("## 4. Checkpoint\n")
R.append(f"Best weights saved with `torch.save(model.state_dict(), \"models/cancel_mlp.pt\")` and loaded into a freshly built `CancelMLP`; the largest absolute difference in validation logits is {diff:.2e}, under the 1e-6 limit (asserted).\n")
R.append("## 5. Comparison on the test set\n")
R.append(f"Both thresholds follow the Stage 2 rule (lowest cost on out-of-fold or validation predictions, never on test): the tree model uses {xgb['threshold']:.2f} from out-of-fold predictions, "
         f"the MLP uses {mlp['threshold']:.2f} from its validation holdout. Cost is INR per 1,000 orders.\n")
R.append(md_table(cmp[["model", "threshold", "pr_auc", "recall", "precision", "cost"]]))
R.append("\n## 6. Recommendation\n")
R.append(rec + "\n")
open("reports/partB_neural_challenger.md", "w").write("\n".join(R) + "\n")
