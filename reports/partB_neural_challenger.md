# Part B Stage 3: Neural-network challenger (PyTorch)

Produced by `scripts/partB_neural.py` (seeds 42, `torch.use_deterministic_algorithms(True)`). Inputs are the 35 columns produced by
the **same fitted preprocessing as Stage 2** (the `build_features -> preprocess` steps of `models/cancel_pipeline.joblib`, full one-hot,
fitted on the training set), converted to dense float32 arrays. The training set is split 80/20 (stratified, seed 42) into
7,654 fitting rows and 1,914 validation rows; the test set is used only for the final comparison.

## 17. Architecture (`src/models.CancelMLP`)

`Linear(35, 64) -> BatchNorm1d(64) -> ReLU -> Linear(64, 32) -> BatchNorm1d(32) -> ReLU -> Linear(32, 1)` (one logit; no batch norm and no
ReLU after the output layer). Every linear layer gets He (Kaiming normal, `nonlinearity="relu"`) initialisation with zero biases.

| layer | formula | params |
|---|---|---|
| Linear 35->64 | 35*64 + 64 | 2,304 |
| BatchNorm1d(64) scale + shift | 2*64 | 128 |
| Linear 64->32 | 64*32 + 32 | 2,080 |
| BatchNorm1d(32) scale + shift | 2*32 | 64 |
| Linear 32->1 | 32*1 + 1 | 33 |
| total |  | 4,609 |

Parameter count by formula **4,609** = `sum(p.numel() for p in model.parameters())` **4,609** (asserted equal). The batch-norm running
mean and variance are buffers, not trainable parameters, so they are not counted.

## 18-19. Loss, optimiser and training loop

`BCEWithLogitsLoss(pos_weight = negatives/positives = 14.277)` on the logit (numerically stable sigmoid + BCE, with each
cancellation weighted to counter the imbalance), Adam (lr 1e-3). `DataLoader` with batches of 256, shuffling on for training. Each
batch runs the five steps in order: `optimizer.zero_grad()`, forward pass, loss, `loss.backward()`, `optimizer.step()`. Validation runs in
`model.eval()` mode inside `torch.no_grad()`.

## 20. Scheduler, early stopping and checkpoint

`ReduceLROnPlateau(mode="max", factor=0.5, patience=3)` on validation PR-AUC; early stopping on validation PR-AUC with patience 8 and a cap
of 60 epochs. The best weights are saved with `torch.save(model.state_dict(), "models/cancel_mlp.pt")`.

| epoch | train_loss | val_loss | val_pr_auc | lr | note |
|---|---|---|---|---|---|
| 1 | 1.2594 | 1.2126 | 0.1475 | 0.0010 | best so far (saved) |
| 2 | 1.1263 | 1.1512 | 0.1778 | 0.0010 | best so far (saved) |
| 3 | 1.0662 | 1.1395 | 0.1854 | 0.0010 | best so far (saved) |
| 4 | 1.0331 | 1.1404 | 0.1914 | 0.0010 | best so far (saved) |
| 5 | 1.0055 | 1.1332 | 0.1974 | 0.0010 | best so far (saved) |
| 6 | 0.9840 | 1.1336 | 0.2011 | 0.0010 | best so far (saved) |
| 7 | 0.9635 | 1.1450 | 0.2027 | 0.0010 | best so far (saved) |
| 8 | 0.9453 | 1.1523 | 0.2006 | 0.0010 | no improvement 1/8 |
| 9 | 0.9311 | 1.1549 | 0.2019 | 0.0010 | no improvement 2/8 |
| 10 | 0.9181 | 1.1585 | 0.2026 | 0.0010 | no improvement 3/8 |
| 11 | 0.9016 | 1.1683 | 0.1993 | 0.0010 | no improvement 4/8 |
| 12 | 0.8830 | 1.1744 | 0.1978 | 0.0005 | no improvement 5/8 |
| 13 | 0.8703 | 1.1841 | 0.1958 | 0.0005 | no improvement 6/8 |
| 14 | 0.8668 | 1.1852 | 0.1955 | 0.0005 | no improvement 7/8 |
| 15 | 0.8598 | 1.1949 | 0.1927 | 0.0005 | no improvement 8/8 -> early stop |

Best epoch **7** (validation PR-AUC 0.2027); training stopped at epoch 15
after 8 epochs without improvement. The `lr` column shows each halving by the scheduler.
The checkpoint is reloaded into a freshly constructed `CancelMLP`; its validation logits match the best model's (max absolute difference
0.0e+00, asserted within 1e-6) and reproduce the best validation PR-AUC.

## 21. Comparison on the test set

Each model's threshold is chosen by the Stage 2 cost rule (INR 120 per missed cancellation, INR 15 per unnecessary call) on data that is
not the test set: training out-of-fold predictions for XGBoost (Stage 2), the validation split for the MLP.

| model | threshold | threshold_rule | pr_auc | recall | precision | cost_inr_per_1000 | tp | fp | fn |
|---|---|---|---|---|---|---|---|---|---|
| Stage 2 best (XGBoost, scale_pos_weight) | 0.5700 | cost sweep on training OOF | 0.3165 | 0.6115 | 0.2101 | 5,323.9967 | 96 | 361 | 61 |
| MLP challenger 64-32 (BN + ReLU) | 0.5800 | cost sweep on validation split | 0.2871 | 0.5478 | 0.1991 | 5,731.6054 | 86 | 346 | 71 |

**Recommendation.** Serve the XGBoost model. On the same 2,392 test orders the MLP reaches PR-AUC
0.287 against 0.317 for XGBoost and costs 5,732 against 5,324 INR per 1,000 orders,
so the network does not earn a place on accuracy or cost.
With only 626 cancellations in the training data and a signal that is close to additive in a handful of tabular inputs, a network has
nothing extra to learn. XGBoost is also explainable order by order with exact SHAP values (Stage 2), which the operations team needs to
justify a call, and it is cheaper to run: a 70 KB file, no PyTorch needed at inference time, millisecond CPU inference. Keep the MLP
as a monitored challenger and retest it if richer inputs (text, sequences of a customer's past orders) become available.
