"""FastAPI service for the Order Intelligence platform (Part E).

Start:  PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
Models are loaded once at start-up from models/. Both pipelines start with the same `build_features` step used in
training, so the restaurant frequency counts are the frozen training-set counts and never recomputed from requests.
"""
from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from mlops.monitoring import METRICS, log_prediction

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["eta"] = joblib.load("models/eta_pipeline.joblib")
    STATE["cancel"] = joblib.load("models/cancel_pipeline.joblib")
    STATE["threshold"] = float(json.load(open("models/cancel_threshold.json"))["threshold"])
    STATE["meta"] = json.load(open("models/model_metadata.json"))
    try:
        STATE["support"] = json.load(open("models/support_config.json"))
    except FileNotFoundError:
        STATE["support"] = {}
    yield
    STATE.clear()


app = FastAPI(title="Order Intelligence API", version="1.0.0", lifespan=lifespan)


class OrderRequest(BaseModel):
    """Inputs known when the order is placed (no customer identifier, no prep_time_min: see the leakage register)."""
    restaurant_id: int = Field(ge=1, le=240)
    order_ts: str = Field(description="YYYY-MM-DD HH:MM[:SS]")
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1, le=100)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0, le=50)
    rider_load: int = Field(ge=0, le=20)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(ge=0, le=1)

    @field_validator("order_ts")
    @classmethod
    def _ts(cls, v: str) -> str:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                datetime.strptime(v, fmt)
                return v
            except ValueError:
                continue
        raise ValueError("order_ts must look like 2026-03-14 19:45")


class SupportRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


@app.exception_handler(RequestValidationError)
async def _validation_error(request: Request, exc: RequestValidationError):
    METRICS.record_error()
    return JSONResponse(status_code=422, content={"detail": jsonable_errors(exc)})


def jsonable_errors(exc: RequestValidationError) -> list:
    return [{"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")} for e in exc.errors()]


def _frame(req: OrderRequest) -> pd.DataFrame:
    return pd.DataFrame([req.model_dump()])


@app.get("/")
def root():
    return {"message": "Welcome to the Order Intelligence API. See /docs for the endpoints."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    meta = STATE["meta"]
    return {
        "eta_model": {"name": meta["eta"]["model"], "version": meta["eta"]["version"], "raw_inputs": meta["eta"]["raw_inputs"],
                      "features": meta["eta"]["features"]},
        "cancel_model": {"name": meta["cancel"]["model"], "version": meta["cancel"]["version"], "features": meta["cancel"]["features"],
                         "threshold": STATE["threshold"]},
        "support_assistant": STATE.get("support", {}),
    }


@app.get("/metrics")
def metrics():
    return METRICS.snapshot()


@app.post("/predict/eta")
def predict_eta(req: OrderRequest):
    t0 = time.perf_counter()
    eta = float(STATE["eta"].predict(_frame(req))[0])
    version = STATE["meta"]["eta"]["version"]
    latency = (time.perf_counter() - t0) * 1000
    METRICS.record_prediction(latency)
    # confidence for a regression: the half-width (minutes) of a +/- 1 RMSE band around the estimate
    log_prediction("/predict/eta", version, round(eta, 3), round(STATE["meta"]["eta"]["test_rmse"], 3), latency)
    return {"eta_minutes": eta, "model_version": version}


@app.post("/predict/cancel-risk")
def predict_cancel(req: OrderRequest):
    t0 = time.perf_counter()
    p = float(STATE["cancel"].predict_proba(_frame(req))[0, 1])
    thr = STATE["threshold"]
    flag = int(p >= thr)
    version = STATE["meta"]["cancel"]["version"]
    latency = (time.perf_counter() - t0) * 1000
    METRICS.record_prediction(latency, flag=flag)
    log_prediction("/predict/cancel-risk", version, {"probability": round(p, 6), "flag": flag}, round(max(p, 1 - p), 6), latency)
    return {"cancel_probability": p, "flag": flag, "threshold": thr, "model_version": version}


@app.post("/support/ask")
def support_ask(req: SupportRequest):
    from app.assistant import support_ask as run
    t0 = time.perf_counter()
    res = run(req.question)
    latency = (time.perf_counter() - t0) * 1000
    METRICS.record_prediction(latency)
    sim = res["guardrails"].get("top_similarity")
    log_prediction("/support/ask", "support-" + STATE.get("support", {}).get("retriever", "na"),
                   {"refused": res["refused"], "sources": res["sources"]}, sim, latency)
    return {"answer": res["answer"], "refused": res["refused"], "sources": res["sources"], "guardrails": res["guardrails"]}
