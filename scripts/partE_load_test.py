"""Part E task 4: send 200 simulated requests through the test client and report latency percentiles + sample logs.

Run from the repository root:  PYTHONPATH=. python scripts/partE_load_test.py
Writes logs/predictions.jsonl (gitignored) and experiments/latency_summary.json.
"""
import json
import os
import time

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from mlops.monitoring import LOG_PATH, METRICS
from src.features import RAW_INPUT_COLS
from src.utils import SEED, set_seed

set_seed(SEED)
if os.path.exists(LOG_PATH):
    os.remove(LOG_PATH)
METRICS.reset()
test = pd.read_csv("data/test.csv").dropna(subset=RAW_INPUT_COLS).sample(90, random_state=SEED)
golden = [g["question"] for g in json.load(open("data/golden_set.json"))]
payloads = []
for _, row in test.iterrows():
    p = {c: row[c] for c in RAW_INPUT_COLS}
    for c in ("restaurant_id", "items", "rider_load", "promo_used"):
        p[c] = int(p[c])
    for c in ("order_value_inr", "distance_km"):
        p[c] = float(p[c])
    payloads.append(p)
requests = [("/predict/eta", p) for p in payloads] + [("/predict/cancel-risk", p) for p in payloads] + \
           [("/support/ask", {"question": q}) for q in (golden + golden[:4])]
order = np.random.default_rng(SEED).permutation(len(requests))
client_ms = []
with TestClient(app) as client:
    client.post("/predict/eta", json=payloads[0]); client.post("/support/ask", json={"question": golden[0]})   # warm-up
    os.remove(LOG_PATH); METRICS.reset()
    for i in order:
        path, body = requests[i]
        t0 = time.perf_counter()
        r = client.post(path, json=body)
        client_ms.append((time.perf_counter() - t0) * 1000)
        assert r.status_code == 200
    snap = client.get("/metrics").json()
c = np.asarray(client_ms)
summary = {"requests": len(c), "server_model_latency_ms": snap["latency"],
           "client_round_trip_ms": {"p50_ms": float(np.percentile(c, 50)), "p95_ms": float(np.percentile(c, 95)),
                                    "p99_ms": float(np.percentile(c, 99)), "mean_ms": float(c.mean())},
           "total_predictions": snap["total_predictions"], "total_errors": snap["total_errors"],
           "cancel_flag_share_last_100": snap["cancel_flag_share_last_100"]}
json.dump(summary, open("experiments/latency_summary.json", "w"), indent=1)
s, cr = summary["server_model_latency_ms"], summary["client_round_trip_ms"]
print(f"{len(c)} requests | counter: predictions {snap['total_predictions']}, errors {snap['total_errors']} | "
      f"gauge: flagged share of last 100 cancel-risk predictions {snap['cancel_flag_share_last_100']:.2f}")
print("| latency (ms) | P50 | P95 | P99 | mean |\n|---|---|---|---|---|")
print(f"| in-handler (model + guards) | {s['p50_ms']:.2f} | {s['p95_ms']:.2f} | {s['p99_ms']:.2f} | {s['mean_ms']:.2f} |")
print(f"| client round trip | {cr['p50_ms']:.2f} | {cr['p95_ms']:.2f} | {cr['p99_ms']:.2f} | {cr['mean_ms']:.2f} |")
lines = open(LOG_PATH).read().splitlines()
print(f"{len(lines)} lines in {LOG_PATH}; 20 sample lines:")
for line in lines[:20]:
    print(line)
