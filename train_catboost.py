"""Tune and train CatBoost for each stage, with the same split, CV folds and metric as the
other models.

    python train_catboost.py
"""
import os
from itertools import product

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from src.catboost import MyCatBoostClassifier
from src.loading import (MODELS_PATH, STAGE_NAMES, STAGE_SUFFIX, categorical_indices,
                         feature_columns, load_split)
from xgboost_scratch_mod import cross_validate

# 2 x 2 x 2 x 2 x 2 = 32 combinations, each with 5-fold CV
PARAM_GRID = {
    "n_estimators": [200, 500],
    "learning_rate": [0.03, 0.1],
    "depth": [4, 6],
    "l2_leaf_reg": [3.0, 10.0],
    "auto_class_weights": [None, "Balanced"],
}
FIXED_PARAMS = {"random_state": 68}


def catboost_path(stage):
    return os.path.join(MODELS_PATH, "CatBoost_Models", f"catboost_{STAGE_SUFFIX[stage]}.joblib")


def train_one(stage):
    X_train, X_test, y_train, y_test = load_split(stage)
    cat_cols = categorical_indices(stage)
    print(f"\n==================== stage {stage}: {STAGE_NAMES[stage]} ====================")

    keys = list(PARAM_GRID)
    best_mean, best_std, best_params = -1, None, None
    for values in product(*PARAM_GRID.values()):
        params = dict(zip(keys, values))
        scores = cross_validate(
            lambda: MyCatBoostClassifier(**params, **FIXED_PARAMS, categorical_features=cat_cols),
            X_train, y_train, k=5,
        )
        if np.mean(scores) > best_mean:
            best_mean, best_std, best_params = np.mean(scores), np.std(scores), params
            print(f"  new best CV F1 = {best_mean:.4f} (+/- {best_std:.4f})  {params}", flush=True)

    print(f"Highest Mean CV F1 = {best_mean:.4f} with config: {best_params}")

    model = MyCatBoostClassifier(**best_params, **FIXED_PARAMS, categorical_features=cat_cols)
    model.fit(X_train.values, y_train.values)
    y_pred = model.predict(X_test.values)
    print("Test F1 (Dropout):", f1_score(y_test, y_pred, pos_label="Dropout"))
    print("Test Accuracy:   ", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    top = pd.Series(model.feature_importances_,
                    index=[c.strip() for c in feature_columns(stage)]).sort_values(ascending=False)
    print("Top 10 features by gain:")
    print(top.head(10).to_string())

    path = catboost_path(stage)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"Saved -> {path}")
    return model


if __name__ == "__main__":
    for stage in (3, 2, 1):
        train_one(stage)
