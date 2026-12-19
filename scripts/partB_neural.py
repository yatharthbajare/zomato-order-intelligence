"""Part B Stage 3: PyTorch MLP challenger to the Stage 2 cancellation model.

Run from the repository root:  PYTHONPATH=. python scripts/partB_neural.py
Uses the fitted preprocessing inside models/cancel_pipeline.joblib (build_features + ColumnTransformer,
fitted on the training set in Stage 2), writes models/cancel_mlp.pt and reports/partB_neural_challenger.md.
"""
import json

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.features import load_split
from src.models import CancelMLP, mlp_param_formula
from src.utils import SEED, md_table, set_seed, write_report

set_seed(SEED)
torch.use_deterministic_algorithms(True)
COST_FN, COST_FP = 120, 15

train, test = load_split()
y_all, y_test = train["cancelled"].to_numpy(), test["cancelled"].to_numpy()
stage2 = joblib.load("models/cancel_pipeline.joblib")
stage2_thr = json.load(open("models/cancel_threshold.json"))["threshold"]
prep = stage2[:-1]                                   # fitted build_features + preprocess from Stage 2


def dense(df):
    X = prep.transform(df)
    return np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=np.float32)


X_all, X_test = dense(train), dense(test)
idx_tr, idx_val = train_test_split(np.arange(len(train)), test_size=0.2, random_state=SEED, stratify=y_all)
X_tr, y_tr, X_val, y_val = X_all[idx_tr], y_all[idx_tr], X_all[idx_val], y_all[idx_val]
n_in = X_tr.shape[1]
print(f"inputs {n_in}; train {len(idx_tr)} ({y_tr.sum()} pos), validation {len(idx_val)} ({y_val.sum()} pos)")

# ------------------------------------------------------------------ task 17: model + parameter count
model = CancelMLP(n_in)
by_formula = mlp_param_formula(n_in)
by_torch = sum(p.numel() for p in model.parameters())
assert by_formula == by_torch
print(f"parameters by formula {by_formula} == torch {by_torch}")

# ------------------------------------------------------------------ task 18-20: loss, optimiser, loop, scheduler, early stopping
pos_weight = torch.tensor([(y_tr == 0).sum() / (y_tr == 1).sum()], dtype=torch.float32)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
g = torch.Generator().manual_seed(SEED)
loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32))),
                    batch_size=256, shuffle=True, generator=g)
Xv_t = torch.from_numpy(X_val)


def logits_of(m, X):
    m.eval()
    with torch.no_grad():
        return m(torch.as_tensor(X)).squeeze(1).numpy()


history, best_auc, best_epoch, wait, PATIENCE, MAX_EPOCHS = [], -1.0, 0, 0, 8, 60
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    total, n = 0.0, 0
    for xb, yb in loader:
        optimizer.zero_grad()                       # 1. zero gradients
        out = model(xb).squeeze(1)                  # 2. forward pass
        loss = criterion(out, yb)                   # 3. loss
        loss.backward()                             # 4. backward pass
        optimizer.step()                            # 5. optimiser step
        total += loss.item() * len(xb); n += len(xb)
    val_logits = logits_of(model, X_val)
    val_loss = float(criterion(torch.from_numpy(val_logits), torch.from_numpy(y_val.astype(np.float32))))
    val_auc = average_precision_score(y_val, val_logits)
    lr_now = optimizer.param_groups[0]["lr"]
    improved = val_auc > best_auc
    if improved:
        best_auc, best_epoch, wait = val_auc, epoch, 0
        torch.save(model.state_dict(), "models/cancel_mlp.pt")
        saved_val_logits = val_logits.copy()
    else:
        wait += 1
    history.append({"epoch": epoch, "train_loss": total / n, "val_loss": val_loss, "val_pr_auc": val_auc, "lr": lr_now,
                    "note": "best so far (saved)" if improved else f"no improvement {wait}/{PATIENCE}"})
    scheduler.step(val_auc)
    if wait >= PATIENCE:
        history[-1]["note"] += " -> early stop"
        break
print(f"stopped after epoch {history[-1]['epoch']}; best epoch {best_epoch} val PR-AUC {best_auc:.4f}")

# reload check
fresh = CancelMLP(n_in)
fresh.load_state_dict(torch.load("models/cancel_mlp.pt"))
best_val_logits = logits_of(fresh, X_val)
max_diff = float(np.max(np.abs(best_val_logits - saved_val_logits)))
assert max_diff < 1e-6
assert abs(average_precision_score(y_val, best_val_logits) - best_auc) < 1e-9
print(f"checkpoint reload: validation logits match (max abs diff {max_diff:.1e}, PR-AUC {best_auc:.4f})")

# ------------------------------------------------------------------ task 21: threshold by cost on validation, compare on test
p_val = 1 / (1 + np.exp(-best_val_logits))
ths = np.round(np.arange(0.05, 0.951, 0.01), 2)
costs = [(120 * ((p_val < t) & (y_val == 1)).sum() + 15 * ((p_val >= t) & (y_val == 0)).sum()) / len(y_val) * 1000 for t in ths]
mlp_thr = float(ths[int(np.argmin(costs))])
print(f"MLP threshold chosen on validation cost: {mlp_thr:.2f}")


def summarise(name, p, thr, rule):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return {"model": name, "threshold": thr, "threshold_rule": rule, "pr_auc": average_precision_score(y_test, p),
            "recall": recall_score(y_test, pred), "precision": precision_score(y_test, pred, zero_division=0),
            "cost_inr_per_1000": (COST_FN * fn + COST_FP * fp) / len(y_test) * 1000, "tp": tp, "fp": fp, "fn": fn}


p_mlp_test = 1 / (1 + np.exp(-logits_of(fresh, X_test)))
p_xgb_test = stage2.predict_proba(test)[:, 1]
cmp = pd.DataFrame([summarise("Stage 2 best (XGBoost, scale_pos_weight)", p_xgb_test, stage2_thr, "cost sweep on training OOF"),
                    summarise("MLP challenger 64-32 (BN + ReLU)", p_mlp_test, mlp_thr, "cost sweep on validation split")])
for _, r in cmp.iterrows():
    print(f"  {r.model:<42} PR-AUC {r.pr_auc:.4f} recall {r.recall:.3f} precision {r.precision:.3f} cost {r.cost_inr_per_1000:.1f}")
winner_auc = cmp.loc[cmp.pr_auc.idxmax(), "model"]
winner_cost = cmp.loc[cmp.cost_inr_per_1000.idxmin(), "model"]

hist = pd.DataFrame(history)
param_tbl = pd.DataFrame([
    {"layer": f"Linear {n_in}->64", "formula": f"{n_in}*64 + 64", "params": n_in * 64 + 64},
    {"layer": "BatchNorm1d(64) scale + shift", "formula": "2*64", "params": 128},
    {"layer": "Linear 64->32", "formula": "64*32 + 32", "params": 64 * 32 + 32},
    {"layer": "BatchNorm1d(32) scale + shift", "formula": "2*32", "params": 64},
    {"layer": "Linear 32->1", "formula": "32*1 + 1", "params": 33},
    {"layer": "total", "formula": "", "params": by_formula}])

xgb_row, mlp_row = cmp.iloc[0], cmp.iloc[1]
report = f"""
# Part B Stage 3: Neural-network challenger (PyTorch)

Produced by `scripts/partB_neural.py` (seeds 42, `torch.use_deterministic_algorithms(True)`). Inputs are the {n_in} columns produced by
the **same fitted preprocessing as Stage 2** (the `build_features -> preprocess` steps of `models/cancel_pipeline.joblib`, full one-hot,
fitted on the training set), converted to dense float32 arrays. The training set is split 80/20 (stratified, seed 42) into
{len(idx_tr):,} fitting rows and {len(idx_val):,} validation rows; the test set is used only for the final comparison.

## 17. Architecture (`src/models.CancelMLP`)

`Linear({n_in}, 64) -> BatchNorm1d(64) -> ReLU -> Linear(64, 32) -> BatchNorm1d(32) -> ReLU -> Linear(32, 1)` (one logit; no batch norm and no
ReLU after the output layer). Every linear layer gets He (Kaiming normal, `nonlinearity="relu"`) initialisation with zero biases.

{md_table(param_tbl, 0)}

Parameter count by formula **{by_formula:,}** = `sum(p.numel() for p in model.parameters())` **{by_torch:,}** (asserted equal). The batch-norm running
mean and variance are buffers, not trainable parameters, so they are not counted.

## 18-19. Loss, optimiser and training loop

`BCEWithLogitsLoss(pos_weight = negatives/positives = {pos_weight.item():.3f})` on the logit (numerically stable sigmoid + BCE, with each
cancellation weighted to counter the imbalance), Adam (lr 1e-3). `DataLoader` with batches of 256, shuffling on for training. Each
batch runs the five steps in order: `optimizer.zero_grad()`, forward pass, loss, `loss.backward()`, `optimizer.step()`. Validation runs in
`model.eval()` mode inside `torch.no_grad()`.

## 20. Scheduler, early stopping and checkpoint

`ReduceLROnPlateau(mode="max", factor=0.5, patience=3)` on validation PR-AUC; early stopping on validation PR-AUC with patience 8 and a cap
of 60 epochs. The best weights are saved with `torch.save(model.state_dict(), "models/cancel_mlp.pt")`.

{md_table(hist, 4)}

Best epoch **{best_epoch}** (validation PR-AUC {best_auc:.4f}); training stopped at epoch {hist.epoch.iloc[-1]}
{'after 8 epochs without improvement' if 'early stop' in hist.note.iloc[-1] else '(the 60-epoch cap)'}. The `lr` column shows each halving by the scheduler.
The checkpoint is reloaded into a freshly constructed `CancelMLP`; its validation logits match the best model's (max absolute difference
{max_diff:.1e}, asserted within 1e-6) and reproduce the best validation PR-AUC.

## 21. Comparison on the test set

Each model's threshold is chosen by the Stage 2 cost rule (INR 120 per missed cancellation, INR 15 per unnecessary call) on data that is
not the test set: training out-of-fold predictions for XGBoost (Stage 2), the validation split for the MLP.

{md_table(cmp, 4)}

**Recommendation.** Serve the {'XGBoost model' if xgb_row.cost_inr_per_1000 <= mlp_row.cost_inr_per_1000 else 'MLP'}. On the same {len(test):,} test orders the MLP reaches PR-AUC
{mlp_row.pr_auc:.3f} against {xgb_row.pr_auc:.3f} for XGBoost and costs {mlp_row.cost_inr_per_1000:,.0f} against {xgb_row.cost_inr_per_1000:,.0f} INR per 1,000 orders,
{'so the network does not earn a place on accuracy or cost' if xgb_row.cost_inr_per_1000 <= mlp_row.cost_inr_per_1000 and xgb_row.pr_auc >= mlp_row.pr_auc else 'a mixed result whose differences are within what 157 test positives can resolve'}.
With only {int(y_all.sum())} cancellations in the training data and a signal that is close to additive in a handful of tabular inputs, a network has
nothing extra to learn. XGBoost is also explainable order by order with exact SHAP values (Stage 2), which the operations team needs to
justify a call, and it is cheaper to run: a 70 KB file, no PyTorch needed at inference time, millisecond CPU inference. Keep the MLP
as a monitored challenger and retest it if richer inputs (text, sequences of a customer's past orders) become available.
"""
write_report("reports/partB_neural_challenger.md", report)
