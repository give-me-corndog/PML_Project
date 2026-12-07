"""Data/model paths, the shared train/test split, and a joblib loader with a __main__ unpickling shim."""
import os
import sys
import warnings
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:  # so `xgboost_scratch_mod` (repo root) is importable from anywhere
    sys.path.insert(0, ROOT)

DATASET_PATH = os.path.join(ROOT, "Processed_Datasets")
MODELS_PATH = os.path.join(ROOT, "Models")
RESULTS_PATH = os.path.join(ROOT, "results")

POS_LABEL = "Dropout"
NEG_LABEL = "Graduate"

# stage 1 = at enrolment, 2 = after 1st semester, 3 = after 2nd semester
STAGES = {1: "for_1st_sem.csv", 2: "for_2nd_sem.csv", 3: "for_3rd_sem_onwards.csv"}
STAGE_NAMES = {1: "At enrolment", 2: "After 1st semester", 3: "After 2nd semester"}
STAGE_SUFFIX = {1: "1stsem", 2: "2ndsem", 3: "3rdsem"}

MODEL_FILES = {
    "adaboost": "AdaBoost_Models/adaboost_{}.joblib",
    "rf": "RandomForest_Models/randomforest_{}.joblib",
    "xgboost": "XGBoost_Models/xgboost_{}.joblib",
    "linearboost": "LinearBoost_Models/linearboost_{}.joblib",
}
BASE_MODELS = list(MODEL_FILES)

# Baselines are scored by eval/run_bench.py for comparison only. They are kept out of BASE_MODELS,
# so the app, the API and the ensemble do not use them.
BASELINE_FILES = {
    "logreg": "LogisticRegression_Models/logreg_{}.joblib",
}
BASELINE_MODELS = list(BASELINE_FILES)

CATEGORICAL_FEATURES = [
    "Marital status", "Application mode", "Course", "Daytime/evening attendance\t",
    "Previous qualification", "Nacionality", "Mother's qualification", "Father's qualification",
    "Mother's occupation", "Father's occupation", "Displaced", "Educational special needs",
    "Debtor", "Tuition fees up to date", "Gender", "Scholarship holder", "International",
]

# split settings shared by every notebook / script, so all scores are comparable
TEST_SIZE, SPLIT_SEED, CV_SEED = 0.2, 67, 420


def public_name(col):
    """Column name as exposed to the API (the raw CSV has a trailing tab on one column)."""
    return col.strip()


@lru_cache(maxsize=None)
def load_stage_df(stage):
    return pd.read_csv(os.path.join(DATASET_PATH, STAGES[stage]))


def feature_columns(stage):
    """Raw (model-order) feature columns for a stage."""
    return [c for c in load_stage_df(stage).columns if c != "Target"]


def categorical_indices(stage):
    cols = feature_columns(stage)
    return [cols.index(c) for c in CATEGORICAL_FEATURES if c in cols]


@lru_cache(maxsize=None)
def load_split(stage):
    """X_train, X_test, y_train, y_test with the project's fixed split (index = original row)."""
    df = load_stage_df(stage)
    X, y = df.drop(columns=["Target"]), df["Target"]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=SPLIT_SEED, stratify=y)


def _install_main_shim():
    """Notebook/script-saved pickles reference __main__.<Class>; point those names at src/."""
    from src.models import TreeNode, MyDecisionTree, MyRandomForest
    from xgboost_scratch_mod import MyXGBoostClassifier, XGBRegressionTree, XGBTreeNode
    main = sys.modules["__main__"]
    for cls in (TreeNode, MyDecisionTree, MyRandomForest,
                MyXGBoostClassifier, XGBRegressionTree, XGBTreeNode):
        if not hasattr(main, cls.__name__):
            setattr(main, cls.__name__, cls)


def model_path(name, stage):
    files = {**MODEL_FILES, **BASELINE_FILES}
    return os.path.join(MODELS_PATH, files[name].format(STAGE_SUFFIX[stage]))


def load_model(name, stage):
    _install_main_shim()
    # AdaBoost joblibs were saved with scikit-learn 1.8.0; predictions are verified identical on
    # 1.9.x (eval/run_bench.py reproduces the notebook scores), so silence the version warning.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InconsistentVersionWarning)
        return joblib.load(model_path(name, stage))


def dropout_col(model):
    return int(np.where(model.classes_ == POS_LABEL)[0][0])
