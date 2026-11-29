"""FastAPI service for the dropout predictor.

Run from the repo root:
    uvicorn api.main:app --reload            # http://127.0.0.1:8000/docs
Allowed CORS origins default to the Vite dev server; override with a comma-separated list:
    ALLOWED_ORIGINS="http://localhost:5173,https://my-frontend.vercel.app" uvicorn api.main:app
"""
import json
import os
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Path, Query
from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel, Field

from api.schemas import ModelName, PredictRequest, PredictResponse, WhatIfResponse, stage_schema, Stage, validate_features
from src.loading import BASE_MODELS, RESULTS_PATH, STAGE_NAMES, STAGES, load_stage_df, public_name
from src.predict import MODEL_NAMES, load_models, p_dropout_batch, predict, to_matrix, label_for
from src.whatif import whatif

# query/path strings aren't coerced into Literal[1, 2, 3], so use bounded ints there
StageQuery = Annotated[int, Query(ge=1, le=3, description="1 = at enrolment, 2 = after 1st sem, 3 = after 2nd sem")]
StagePath = Annotated[int, Path(ge=1, le=3)]

DEFAULT_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"
STATE = {}

def load_results():
    """metrics.json and test_predictions.csv from eval/run_bench.py (None if not generated yet)."""
    metrics_path = os.path.join(RESULTS_PATH, "metrics.json")
    preds_path = os.path.join(RESULTS_PATH, "test_predictions.csv")
    metrics = json.load(open(metrics_path)) if os.path.exists(metrics_path) else None
    preds = pd.read_csv(preds_path) if os.path.exists(preds_path) else None
    return metrics, preds


@asynccontextmanager
async def lifespan(app):
    load_models()  # every model x stage, once
    for stage in STAGES:
        stage_schema(stage)
    STATE["metrics"], STATE["preds"] = load_results()
    yield
    STATE.clear()


app = FastAPI(title="Student Dropout Predictor API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("ALLOWED_ORIGINS", DEFAULT_ORIGINS).split(",") if o.strip()],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _results(key):
    value = STATE.get(key)
    if value is None:
        raise HTTPException(503, "results not generated yet: run `python -m eval.run_bench`")
    return value


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": len(load_models()), "results_loaded": STATE.get("preds") is not None}


@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(req: PredictRequest):
    out = predict(req.stage, req.model, req.features)
    X = to_matrix(req.stage, req.features)
    others = {m: float(p_dropout_batch(req.stage, m, X)[0]) for m in MODEL_NAMES if m != req.model}
    return {"stage": req.stage, "model": req.model, **out, "others": others}


@app.post("/whatif", response_model=WhatIfResponse)
def whatif_endpoint(req: PredictRequest):
    p_before = float(p_dropout_batch(req.stage, req.model, to_matrix(req.stage, req.features))[0])
    return {"stage": req.stage, "model": req.model, "p_before": p_before,
            "changes": whatif(req.stage, req.model, req.features)}

class BatchRequest(BaseModel):
    stage: Stage
    model: ModelName = "ensemble"
    rows: list[dict[str, float | None]] = Field(max_length=5000)

@app.post("/predict_batch")
def predict_batch(req: BatchRequest):
    results, good = [], []
    for i, row in enumerate(req.rows):
        feats = {k: v for k, v in row.items() if v is not None}  # blank/non-numeric cells arrive as null
        problems = validate_features(req.stage, feats)
        results.append({"row": i, "p_dropout": None, "label": None, "error": "; ".join(problems) or None})
        if not problems:
            good.append(i)
    if good:
        X = to_matrix(req.stage, [req.rows[i] for i in good])
        for i, p in zip(good, p_dropout_batch(req.stage, req.model, X)):
            results[i].update(p_dropout=float(p), label=label_for(float(p)))
    return {"stage": req.stage, "model": req.model, "results": results}

def _student_summary(r, model):
    return {
        "row": int(r["row"]),
        "y_true": r["y_true"],
        "p_dropout": float(r[f"p_{model}"]),
        "label": r[f"pred_{model}"],
        "correct": r[f"pred_{model}"] == r["y_true"],
        "p_by_model": {m: float(r[f"p_{m}"]) for m in MODEL_NAMES},
    }


@app.get("/students")
def students(
    stage: StageQuery = 3,
    model: ModelName = "ensemble",
    filter: Literal["all", "misclassified", "disagree"] = "all",
    sort: Literal["risk", "row"] = "risk",
    limit: int = Query(50, ge=1, le=1000),
    offset: int = Query(0, ge=0),
):
    """Test-set students for one stage. `disagree` = the four base models don't all predict the same label."""
    df = _results("preds")
    df = df[df["stage"] == stage]
    if filter == "misclassified":
        df = df[df[f"pred_{model}"] != df["y_true"]]
    elif filter == "disagree":
        df = df[df[[f"pred_{m}" for m in BASE_MODELS]].nunique(axis=1) > 1]
    df = df.sort_values(f"p_{model}", ascending=False) if sort == "risk" else df.sort_values("row")
    page = df.iloc[offset: offset + limit]
    return {"stage": stage, "model": model, "filter": filter, "total": int(len(df)),
            "items": [_student_summary(r, model) for _, r in page.iterrows()]}


@app.get("/students/{row}")
def student(row: int, stage: StageQuery = 3):
    """One student's features for a stage (ready to POST to /predict) plus every model's prediction."""
    df = load_stage_df(stage)
    if not 0 <= row < len(df):
        raise HTTPException(404, f"row {row} not found (0..{len(df) - 1})")
    rec = df.iloc[row]
    features = {public_name(c): (int(v) if float(v).is_integer() else float(v))
                for c, v in rec.drop("Target").items()}
    preds = STATE.get("preds")
    hit = None if preds is None else preds[(preds["stage"] == stage) & (preds["row"] == row)]
    if hit is not None and len(hit):
        p_by_model = {m: float(hit.iloc[0][f"p_{m}"]) for m in MODEL_NAMES}
    else:  # training-set row (or no results file): score it live
        X = to_matrix(stage, features)
        p_by_model = {m: float(p_dropout_batch(stage, m, X)[0]) for m in MODEL_NAMES}
    return {"row": row, "stage": stage, "in_test_set": bool(hit is not None and len(hit)),
            "y_true": rec["Target"], "features": features, "p_by_model": p_by_model}


@app.get("/metrics")
def metrics():
    return _results("metrics")


@app.get("/schema/{stage}")
def schema(stage: StagePath):
    return {"stage": stage, "name": STAGE_NAMES[stage], "models": MODEL_NAMES,
            "features": stage_schema(stage)}
