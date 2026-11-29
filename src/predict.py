"""Shared prediction entry point used by the API, the eval bench and the what-if engine.

    predict(stage, model, features) -> {"p_dropout", "label", "contributions"}

stage    : 1 (at enrolment), 2 (after 1st sem), 3 (after 2nd sem)
model    : "adaboost" | "rf" | "xgboost" | "linearboost" | "ensemble"
features : {feature name (trailing whitespace stripped): value} for every feature of that stage

contributions is a list of {"feature", "value"} sorted by |value|. A positive value pushes the
student toward Dropout. Units depend on the model:
  adaboost     summed alpha-weighted tree votes, each tree's vote split over the features on its path
               (exact per-feature votes for stumps)
  linearboost  alpha-weighted SEFR linear evidence, sum_m alpha_m * w_mj * x_j
  rf, xgboost, ensemble
               change in p_dropout when that feature is reset to the training median (numeric)
               or mode (categorical)
"""
import os
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.loading import (BASE_MODELS, CATEGORICAL_FEATURES, MODELS_PATH, NEG_LABEL, POS_LABEL,
                         STAGE_SUFFIX, STAGES, dropout_col, feature_columns, load_model,
                         load_split, public_name)

MODEL_NAMES = BASE_MODELS + ["ensemble"]


def ensemble_path(stage):
    return os.path.join(MODELS_PATH, "Ensemble_Models", f"ensemble_{STAGE_SUFFIX[stage]}.joblib")


@lru_cache(maxsize=None)
def load_models():
    """Load every base model (and a saved ensemble, if any) for every stage, once."""
    models = {(name, stage): load_model(name, stage) for name in BASE_MODELS for stage in STAGES}
    for stage in STAGES:
        if os.path.exists(ensemble_path(stage)):
            models[("ensemble", stage)] = joblib.load(ensemble_path(stage))
    return models


@lru_cache(maxsize=None)
def public_features(stage):
    return [public_name(c) for c in feature_columns(stage)]


@lru_cache(maxsize=None)
def baseline_row(stage):
    """Reference student: training median for numeric features, mode for categorical ones."""
    X_train = load_split(stage)[0]
    return np.array([
        X_train[c].mode().iloc[0] if c in CATEGORICAL_FEATURES else X_train[c].median()
        for c in X_train.columns
    ], dtype=float)


def to_matrix(stage, rows):
    """rows: a dict or a list of dicts keyed by public feature names -> float array in model order."""
    if isinstance(rows, dict):
        rows = [rows]
    names = public_features(stage)
    return np.array([[float(r[n]) for n in names] for r in rows], dtype=float)


def p_dropout_batch(stage, model, X):
    """P(Dropout) for each row of X (float array in model column order)."""
    X = np.asarray(X, dtype=float)
    models = load_models()
    if model == "ensemble":
        saved = models.get(("ensemble", stage))
        if saved is not None:
            return saved.predict_proba(X)[:, dropout_col(saved)]
        # placeholder until a tuned ensemble_{stage}.joblib exists: equal-weight soft vote
        return np.mean([p_dropout_batch(stage, m, X) for m in BASE_MODELS], axis=0)
    m = models[(model, stage)]
    if hasattr(m, "feature_names_in_"):  # fitted on a DataFrame (the sklearn AdaBoost wrapper)
        X = pd.DataFrame(X, columns=m.feature_names_in_)
    return m.predict_proba(X)[:, dropout_col(m)]


def label_for(p):
    return POS_LABEL if p >= 0.5 else NEG_LABEL


# ----------------------------- contributions -----------------------------------
def _adaboost_contrib(m, x):
    out = np.zeros(len(x))
    for alpha, est in zip(m.estimator_weights_, m.estimators_):
        if alpha == 0:
            continue
        vote = alpha if est.predict(x.reshape(1, -1))[0] == POS_LABEL else -alpha
        feats = sorted(set(est.decision_path_features(x)))
        for f in feats:
            out[f] += vote / len(feats)
    return out


def _linearboost_contrib(m, x):
    c = m.feature_contributions(x.reshape(1, -1))[0]
    return c if m.classes_[1] == POS_LABEL else -c


def _occlusion_contrib(stage, model, x, p):
    base = baseline_row(stage)
    X_rep = np.tile(x, (len(x), 1))
    X_rep[np.arange(len(x)), np.arange(len(x))] = base
    return p - p_dropout_batch(stage, model, X_rep)


def contributions(stage, model, x, p):
    models = load_models()
    if model == "adaboost":
        c = _adaboost_contrib(models[(model, stage)], x)
    elif model == "linearboost":
        c = _linearboost_contrib(models[(model, stage)], x)
    else:
        c = _occlusion_contrib(stage, model, x, p)
    names = public_features(stage)
    order = np.argsort(-np.abs(c), kind="stable")
    return [{"feature": names[i], "value": float(c[i])} for i in order]


def predict(stage, model, features):
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}")
    if model not in MODEL_NAMES:
        raise ValueError(f"Unknown model {model!r}")
    x = to_matrix(stage, features)[0]
    p = float(p_dropout_batch(stage, model, x.reshape(1, -1))[0])
    return {"p_dropout": p, "label": label_for(p), "contributions": contributions(stage, model, x, p)}


def predict_frame(stage, model, X: pd.DataFrame):
    """Vectorised P(Dropout) for a DataFrame with the stage's raw columns."""
    return p_dropout_batch(stage, model, X[feature_columns(stage)].to_numpy(dtype=float))
