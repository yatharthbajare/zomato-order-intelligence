"""In-process metrics for the API: a counter, a gauge and a latency distribution, plus the JSONL prediction log.

The prediction log never stores the raw request body, personal data or keys: only timestamp, model version,
endpoint, the prediction, a confidence value and the latency.
"""
from __future__ import annotations

import json
import os
import threading
from collections import deque
from datetime import datetime, timezone

import numpy as np

LOG_PATH = os.environ.get("PREDICTION_LOG", "logs/predictions.jsonl")


class Metrics:
    def __init__(self, window: int = 100):
        self._lock = threading.Lock()
        self.total_predictions = 0              # counter
        self.total_errors = 0                   # counter
        self._flags = deque(maxlen=window)      # last 100 cancel-risk flags -> gauge
        self.latencies_ms: list[float] = []     # latency distribution

    def record_prediction(self, latency_ms: float, flag: int | None = None) -> None:
        with self._lock:
            self.total_predictions += 1
            self.latencies_ms.append(latency_ms)
            if flag is not None:
                self._flags.append(int(flag))

    def record_error(self) -> None:
        with self._lock:
            self.total_errors += 1

    @property
    def flag_share_last_100(self) -> float:
        with self._lock:
            return float(np.mean(self._flags)) if self._flags else 0.0

    def latency_percentiles(self) -> dict:
        with self._lock:
            if not self.latencies_ms:
                return {"p50_ms": None, "p95_ms": None, "p99_ms": None, "mean_ms": None, "n": 0}
            a = np.asarray(self.latencies_ms)
        return {"p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
                "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean()), "n": int(len(a))}

    def snapshot(self) -> dict:
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                "cancel_flag_share_last_100": self.flag_share_last_100, "latency": self.latency_percentiles()}

    def reset(self) -> None:
        with self._lock:
            self.total_predictions = self.total_errors = 0
            self._flags.clear()
            self.latencies_ms.clear()


METRICS = Metrics()


def log_prediction(endpoint: str, model_version: str, prediction, confidence, latency_ms: float, path: str | None = None) -> dict:
    record = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "model_version": model_version,
              "endpoint": endpoint, "prediction": prediction, "confidence": confidence, "latency_ms": round(latency_ms, 3)}
    path = path or LOG_PATH
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return record
