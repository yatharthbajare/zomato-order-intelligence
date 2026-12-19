# Decision records and risk register

## DR-1: Exclude `prep_time_min`, keep `rider_load` (leakage register)

* **Context.** Both columns correlate with delivery time and cancellation. `prep_time_min` is the actual kitchen time, measured when the food is
  ready; `rider_load` is the number of orders already assigned to the rider when the platform computes the estimate.
* **Decision.** Exclude `prep_time_min` from every model and the API request; use the restaurant's historical `avg_prep_min` instead. Keep `rider_load`.
* **Consequence.** The ETA model gives up some accuracy that would only exist in hindsight, but the offline metrics are honest about what
  serving can achieve. `prep_time_min` is still monitored for drift as a data input ("not a model feature").

## DR-2: Freeze restaurant frequency counts inside the pipeline (training-serving skew)

* **Context.** Frequency encoding needs the number of training orders per restaurant; a plain function cannot remember it, and recomputing it
  from request data would make the same order score differently in batch and online.
* **Decision.** `build_features(df, freq_counts)` is the first step of both saved pipelines as
  `FunctionTransformer(build_features, kw_args={"freq_counts": ...})`; the API calls the pipelines and nothing else.
* **Consequence.** Training and serving share one code path; `tests/api_checks.py` proves API = offline output within 1e-9. New restaurants get
  a count of 0 until the next retrain.

## DR-3: Choose the cancellation threshold by business cost, not at 0.5

* **Context.** A missed cancellation costs INR 120 (wasted dispatch); an unnecessary confirmation call costs INR 15. The XGBoost model is trained
  with `scale_pos_weight`, so its probabilities are inflated and 0.5 has no business meaning.
* **Decision.** Sweep thresholds 0.05 to 0.95 on 5-fold out-of-fold training predictions and keep the cheapest (0.57), saved in
  `models/cancel_threshold.json`. The test set is only used to report the cost afterwards.
* **Consequence.** Lower expected cost than 0.5 on the test set (see `reports/partB_cancel_risk.md`). The threshold must be re-derived whenever
  the costs or the model change, and the oversight bands are derived from the same sweep.

## DR-4: Serve the XGBoost model, keep the MLP as a challenger

* **Context.** The PyTorch MLP reaches a lower test PR-AUC and a higher cost than XGBoost on the same test orders.
* **Decision.** Serve `models/cancel_pipeline.joblib` (XGBoost); keep `models/cancel_mlp.pt` for periodic re-evaluation.
* **Consequence.** Exact SHAP explanations per order, a 70 KB artefact and no PyTorch at serving time.

## DR-5: Local open models for Part D, with deterministic fallbacks; rule-based injection classifier

* **Context.** The brief allows a small local model (Qwen2.5-0.5B), all-MiniLM-L6-v2 and a cross-encoder, or documented stubs. The first build
  ran with the stubs because the Hugging Face hub was blocked; once it was allowed, the real models were run.
* **Decision.** Use Qwen2.5-0.5B-Instruct, all-MiniLM-L6-v2 and ms-marco-MiniLM-L-6-v2 by default, each falling back automatically (with a printed
  notice) to the stub, TF-IDF or no re-ranker if it cannot be loaded. Qwen 0.5B is **not** used as the level-2 injection classifier: it answered NO
  to all 10 test attacks, so the rule-based intent classifier stays.
* **Consequence.** Retrieval improves (MRR 0.86 with re-ranking versus 0.74 for the best TF-IDF retriever) and no golden question is refused, but the
  0.5B generator sometimes contradicts the policy it was given, and the 0.5B judge does not notice; human review of accuracy remains necessary.

## DR-6: Docker image installs a serving subset of the requirements

* **Context.** `requirements.txt` pins PyTorch and `transformers` for full reproduction; on Linux a default-index PyTorch pulls multi-gigabyte
  CUDA libraries, and the serving container does not need the language model.
* **Decision.** The Dockerfile installs `requirements-api.txt` (same pins, minus PyTorch / transformers / SHAP) before copying the code, and
  rebuilds the Chroma store at build time; the image sets `SUPPORT_LLM=stub`, `EMBEDDING_BACKEND=tfidf` and `RERANKER=none`.
* **Consequence.** A smaller image with cached dependency layers and a working `/support/ask` inside the container (fallback path). Serving the
  real models from the container would require adding the CPU PyTorch wheel and `transformers` to that file and about 1 GB of model downloads.

## Risk register

| # | risk | likelihood | impact | mitigation / owner |
|---|---|---|---|---|
| R1 | Input drift (new city, monsoon, longer trips) degrades the ETA | medium | high | weekly PSI/KS on all inputs (`mlops/drift.py`); retraining rule in the Part E report |
| R2 | Cancel-risk flags fall unevenly on cash-on-delivery customers or some cities | medium | medium | per-city and per-payment-mode flag rates in monitoring; flag only triggers a polite confirmation; human decision in the high band |
| R3 | Support assistant states a policy that does not exist or contradicts the retrieved one (seen in Part D: Q7, Q12) | medium | high | threshold guard, "answer only from context" prompt, judge groundedness score, human review of low-similarity answers |
| R4 | Prompt injection or data exfiltration through `/support/ask` | medium | high | two-level input guard, output guard masking PII and unknown links, no secrets in prompts |
| R5 | Personal data leaks through prediction logs | low | high | logs carry no identifiers or request bodies; `logs/` is gitignored |
| R6 | A tampered model file executes code on load | low | high | load only from `models/` in this repository; SHA-256 hashes recorded in the reports and model cards |
| R7 | Rare-event metrics are noisy (about 30 cancellations per city in the test set) | high | medium | report fold standard deviations; re-check fairness on larger windows before acting |
