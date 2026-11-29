"""Request/response models and the per-stage feature schema used for validation and /schema."""
import json
import os
from functools import lru_cache
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator

from src.loading import CATEGORICAL_FEATURES, ROOT, STAGES, load_stage_df, public_name
from src.predict import MODEL_NAMES, baseline_row

Stage = Literal[1, 2, 3]
ModelName = Literal["adaboost", "rf", "xgboost", "linearboost", "ensemble"]
assert set(ModelName.__args__) == set(MODEL_NAMES)

# numeric inputs may go this far (as a fraction of the observed range) outside the data's min/max
NUMERIC_SLACK = 0.1
LABELS_PATH = os.path.join(ROOT, "src", "labels.json")


@lru_cache(maxsize=None)
def labels():
    with open(LABELS_PATH) as f:
        data = json.load(f)
    data.pop("_meta", None)
    return data


@lru_cache(maxsize=None)
def stage_schema(stage):
    """One entry per feature, in model order: type, bounds, default, and options for categoricals."""
    df = load_stage_df(stage).drop(columns=["Target"])
    base = baseline_row(stage)
    out = []
    for j, col in enumerate(df.columns):
        name = public_name(col)
        values = df[col]
        integer = bool(np.all(np.mod(values, 1) == 0))
        default = float(base[j])
        entry = {"name": name, "default": int(default) if integer else round(default, 4)}
        if col in CATEGORICAL_FEATURES:
            codes = sorted(int(v) for v in values.unique())
            entry["type"] = "binary" if set(codes) <= {0, 1} else "categorical"
            names = labels().get(name, {})
            entry["options"] = [{"value": c, "label": names.get(str(c), f"Code {c}")} for c in codes]
        else:
            entry.update(type="numeric", integer=integer,
                         min=float(values.min()), max=float(values.max()))
        out.append(entry)
    return out


@lru_cache(maxsize=None)
def schema_index(stage):
    return {f["name"]: f for f in stage_schema(stage)}


def validate_features(stage, features):
    """Return a list of human-readable problems with `features` for this stage (empty if valid)."""
    spec = schema_index(stage)
    problems = []
    missing = [n for n in spec if n not in features]
    unknown = [n for n in features if n not in spec]
    if missing:
        problems.append(f"missing features for stage {stage}: {missing}")
    if unknown:
        problems.append(f"unknown features for stage {stage}: {unknown}")
    for name, value in features.items():
        f = spec.get(name)
        if f is None:
            continue
        if not np.isfinite(value):
            problems.append(f"{name!r} must be a finite number")
        elif f["type"] in ("binary", "categorical"):
            allowed = [o["value"] for o in f["options"]]
            if value not in allowed:
                problems.append(f"{name!r}={value:g} is not a known code; expected one of {allowed}")
        else:
            if f["integer"] and value != int(value):
                problems.append(f"{name!r} must be a whole number")
            slack = NUMERIC_SLACK * (f["max"] - f["min"])
            lo, hi = f["min"] - slack, f["max"] + slack
            if not lo <= value <= hi:
                problems.append(f"{name!r}={value:g} is outside the allowed range [{lo:g}, {hi:g}]")
    return problems


class PredictRequest(BaseModel):
    stage: Stage = Field(description="1 = at enrolment, 2 = after 1st semester, 3 = after 2nd semester")
    model: ModelName = "ensemble"
    features: dict[str, float] = Field(description="every feature of the stage, keyed by name (see /schema/{stage})")

    @model_validator(mode="after")
    def _check_features(self):
        problems = validate_features(self.stage, self.features)
        if problems:
            raise ValueError("; ".join(problems))
        return self


class Contribution(BaseModel):
    feature: str
    value: float


class PredictResponse(BaseModel):
    stage: Stage
    model: ModelName
    p_dropout: float
    label: str
    contributions: list[Contribution]
    others: dict[str, float] = Field(description="p_dropout from every other model for the same input")


class WhatIfChange(BaseModel):
    change: str
    p_before: float
    p_after: float
    flips: bool


class WhatIfResponse(BaseModel):
    stage: Stage
    model: ModelName
    p_before: float
    changes: list[WhatIfChange]


assert set(STAGES) == set(Stage.__args__)
