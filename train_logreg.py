"""Tune and train the from-scratch logistic regression baseline for each stage.

Uses the same split (test_size=0.2, random_state=67, stratified), 5-fold CV (seed 420) and
F1-on-Dropout metric as the AdaBoost, Random Forest, XGBoost and LinearBoost models, so scores are
comparable.

    python train_logreg.py      # saves Models/LogisticRegression_Models/logreg_{1st,2nd,3rd}sem.joblib
"""
import os
from itertools import product

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from src.loading import STAGE_NAMES, categorical_indices, feature_columns, load_split, model_path
from src.logreg import MyLogisticRegression
from xgboost_scratch_mod import cross_validate

PARAM_GRID = {
    "reg_lambda": [0.01, 0.1, 1.0, 10.0, 100.0],
    "class_weight": [None, "balanced"],
}


def train_one(stage):
    X_train, X_test, y_train, y_test = load_split(stage)
    cat_cols = categorical_indices(stage)
    print(f"\n==================== stage {stage}: {STAGE_NAMES[stage]} ====================")

    keys = list(PARAM_GRID)
    best_mean, best_std, best_params = -1, None, None
    for values in product(*PARAM_GRID.values()):
        params = dict(zip(keys, values))
        scores = cross_validate(
            lambda: MyLogisticRegression(**params, categorical_features=cat_cols),
            X_train, y_train, k=5,
        )
        print(f"  CV F1 = {np.mean(scores):.4f} (+/- {np.std(scores):.4f})  {params}")
        if np.mean(scores) > best_mean:
            best_mean, best_std, best_params = np.mean(scores), np.std(scores), params

    print(f"Highest Mean CV F1 = {best_mean:.4f} (+/- {best_std:.4f}) with config: {best_params}")

    model = MyLogisticRegression(**best_params, categorical_features=cat_cols)
    model.fit(X_train.values, y_train.values)
    y_pred = model.predict(X_test.values)
    print(f"Newton iterations: {model.n_iter_}")
    print("Test F1 (Dropout):", f1_score(y_test, y_pred, pos_label="Dropout"))
    print("Test Accuracy:   ", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    # mean |log-odds contribution| on the test set, as a global importance
    contrib = np.abs(model.feature_contributions(X_test.values)).mean(axis=0)
    top = pd.Series(contrib, index=[c.strip() for c in feature_columns(stage)]).sort_values(ascending=False)
    print("Top 10 features by mean |log-odds contribution|:")
    print(top.head(10).to_string())

    path = model_path("logreg", stage)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"Saved -> {path}")
    return model


if __name__ == "__main__":
    for stage in (3, 2, 1):
        train_one(stage)
