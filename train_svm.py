"""Tune and train the from-scratch RBF SVM for each stage.

Uses the same split (test_size=0.2, random_state=67, stratified), 5-fold CV (seed 420) and
F1-on-Dropout metric as the other models, so scores are comparable. The SVM is NOT part of the
ensemble or the API; its scores go to results/svm_metrics.json via eval/run_svm_bench.py.

    python train_svm.py      # saves Models/SVM_Models/svm_{1st,2nd,3rd}sem.joblib
"""
import os
from itertools import product

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score

from src.loading import STAGE_NAMES, STAGE_SUFFIX, categorical_indices, load_split
from src.svm import MySVMClassifier
from xgboost_scratch_mod import cross_validate

PARAM_GRID = {
    "C": [0.1, 1.0, 10.0, 100.0],
    "gamma": [0.1, 0.3, 1.0, 3.0],   # multipliers on sklearn's "scale" RBF width
}
SVM_DIR = "Models/SVM_Models"


def svm_path(stage):
    return os.path.join(SVM_DIR, f"svm_{STAGE_SUFFIX[stage]}.joblib")


def train_one(stage):
    X_train, X_test, y_train, y_test = load_split(stage)
    cat_cols = categorical_indices(stage)
    print(f"\n==================== stage {stage}: {STAGE_NAMES[stage]} ====================")

    keys = list(PARAM_GRID)
    best_mean, best_std, best_params = -1, None, None
    for values in product(*PARAM_GRID.values()):
        params = dict(zip(keys, values))
        scores = cross_validate(
            lambda: MySVMClassifier(**params, categorical_features=cat_cols),
            X_train, y_train, k=5,
        )
        if np.mean(scores) > best_mean:
            best_mean, best_std, best_params = np.mean(scores), np.std(scores), params
            print(f"  new best CV F1 = {best_mean:.4f} (+/- {best_std:.4f})  {params}", flush=True)

    print(f"Highest Mean CV F1 = {best_mean:.4f} with config: {best_params}")

    model = MySVMClassifier(**best_params, categorical_features=cat_cols)
    model.fit(X_train.values, y_train.values)
    y_pred = model.predict(X_test.values)
    print(f"Support vectors: {model.n_support_}  SMO iterations: {model.n_iter_}")
    print("Test F1 (Dropout):", f1_score(y_test, y_pred, pos_label="Dropout"))
    print("Test Accuracy:   ", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    os.makedirs(SVM_DIR, exist_ok=True)
    path = svm_path(stage)
    joblib.dump(model, path)
    print(f"Saved -> {path}")
    return model


if __name__ == "__main__":
    for stage in (3, 2, 1):
        train_one(stage)
