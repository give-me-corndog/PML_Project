import os
import numpy as np
import pandas as pd
import joblib
from itertools import product
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score, classification_report


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))



# Regression tree fitted on gradients/hessians (one boosting round)

class XGBTreeNode:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold  # go left if x[feature] <= threshold
        self.left = left
        self.right = right
        self.value = value          # leaf weight (leaves only)

    def is_leaf(self):
        return self.value is not None


class XGBRegressionTree:
    def __init__(self, max_depth=3, reg_lambda=1.0, gamma=0.0, min_child_weight=1.0):
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.min_child_weight = min_child_weight

    def fit(self, Xb, g, h, features, cut_points, gain_importance):
        # Xb: binned X (int codes), Xb[i, j] = k  <=>  X[i, j] <= cut_points[j][k] (and > the previous cut)
        self.cut_points = cut_points
        self.gain_importance = gain_importance  # shared array, accumulates total gain per feature
        self.features = features                # columns this tree may split on (colsample)
        self.root = self._grow(Xb, g, h, depth=0)
        return self

    def _leaf_weight(self, G, H):
        return -G / (H + self.reg_lambda)

    def _score(self, G, H):
        return G * G / (H + self.reg_lambda)

    def _best_split(self, Xb, g, h, G, H):
        # histogram method: sum g and h per bin, then every "bin <= k" split is a cumulative sum
        best_gain, best_feat, best_bin = 0.0, None, None
        parent = self._score(G, H)
        mcw = self.min_child_weight

        for j in self.features:
            n_bins = len(self.cut_points[j])
            if n_bins < 2:
                continue
            GL = np.cumsum(np.bincount(Xb[:, j], weights=g, minlength=n_bins))[:-1]
            HL = np.cumsum(np.bincount(Xb[:, j], weights=h, minlength=n_bins))[:-1]
            GR, HR = G - GL, H - HL

            # keep enough hessian ("weight") on each side of the split
            valid = (HL >= mcw) & (HR >= mcw)
            if not valid.any():
                continue

            gain = 0.5 * (self._score(GL, HL) + self._score(GR, HR) - parent) - self.gamma
            gain = np.where(valid, gain, -np.inf)
            k = np.argmax(gain)
            if gain[k] > best_gain:
                best_gain, best_feat, best_bin = gain[k], j, k

        return best_feat, best_bin, best_gain

    def _grow(self, Xb, g, h, depth):
        G, H = g.sum(), h.sum()
        if depth >= self.max_depth or len(g) < 2 or H < 2 * self.min_child_weight:
            return XGBTreeNode(value=self._leaf_weight(G, H))

        feat, k, gain = self._best_split(Xb, g, h, G, H)
        if feat is None:  # no split with positive gain -> prune here
            return XGBTreeNode(value=self._leaf_weight(G, H))

        self.gain_importance[feat] += gain
        left = Xb[:, feat] <= k
        return XGBTreeNode(
            feature=feat,
            threshold=self.cut_points[feat][k],  # raw-value threshold, used at predict time
            left=self._grow(Xb[left], g[left], h[left], depth + 1),
            right=self._grow(Xb[~left], g[~left], h[~left], depth + 1),
        )

    def predict(self, X):
        out = np.empty(X.shape[0])
        self._predict_into(self.root, X, np.arange(X.shape[0]), out)
        return out

    def _predict_into(self, node, X, idx, out):
        # vectorised: route a whole batch of rows down the tree at once
        if node.is_leaf():
            out[idx] = node.value
            return
        left = X[idx, node.feature] <= node.threshold
        self._predict_into(node.left, X, idx[left], out)
        self._predict_into(node.right, X, idx[~left], out)



# The boosted classifier (sklearn-compatible so it works with the group's cross_validate)

class MyXGBoostClassifier(ClassifierMixin, BaseEstimator):

    def __init__(self, n_estimators=100, max_depth=3, learning_rate=0.1, reg_lambda=1.0,
                 gamma=0.0, min_child_weight=1.0, subsample=1.0, colsample_bytree=1.0,
                 max_bin=256, random_state=None):
        self.n_estimators = n_estimators
        self.max_bin = max_bin
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=float)
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError("MyXGBoostClassifier only supports binary classification")
        y_enc = y_enc.astype(float)  # 1 = classes_[1]
        n, d = X.shape
        self.n_features_in_ = d
        rng = np.random.default_rng(self.random_state)

        # 0. bin each feature once: candidate thresholds are the unique values,
        #    or quantiles if a feature has more than max_bin unique values
        cut_points, Xb = [], np.empty((n, d), dtype=np.int64)
        for j in range(d):
            cuts = np.unique(X[:, j])
            if len(cuts) > self.max_bin:
                cuts = np.unique(np.quantile(X[:, j], np.linspace(0, 1, self.max_bin)))
            cut_points.append(cuts)
            Xb[:, j] = np.searchsorted(cuts, X[:, j], side="left")

        # 1. base score = log-odds of the positive class
        p0 = np.clip(y_enc.mean(), 1e-6, 1 - 1e-6)
        self.base_score_ = np.log(p0 / (1 - p0))
        F = np.full(n, self.base_score_)

        self.trees_ = []
        gain_importance = np.zeros(d)
        n_rows = max(1, int(round(self.subsample * n)))
        n_cols = max(1, int(round(self.colsample_bytree * d)))

        for _ in range(self.n_estimators):
            # 2. gradients and hessians of the logistic loss
            p = sigmoid(F)
            g = p - y_enc
            h = p * (1 - p)

            rows = rng.choice(n, n_rows, replace=False) if n_rows < n else np.arange(n)
            cols = np.sort(rng.choice(d, n_cols, replace=False)) if n_cols < d else np.arange(d)

            # 3. fit a tree on (g, h)
            tree = XGBRegressionTree(self.max_depth, self.reg_lambda, self.gamma,
                                     self.min_child_weight)
            tree.fit(Xb[rows], g[rows], h[rows], cols, cut_points, gain_importance)
            self.trees_.append(tree)

            # 4. shrink and add to the running scores (for ALL rows, not just the subsample)
            F += self.learning_rate * tree.predict(X)

        total = gain_importance.sum()
        self.feature_importances_ = gain_importance / total if total > 0 else gain_importance
        return self

    def decision_function(self, X):
        check_is_fitted(self, "trees_")
        X = check_array(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}")
        F = np.full(X.shape[0], self.base_score_)
        for tree in self.trees_:
            F += self.learning_rate * tree.predict(X)
        return F

    def predict_proba(self, X):
        p = sigmoid(self.decision_function(X))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] > 0.5).astype(int)]



# CV helpers (same as AdaBoost_and_TreeBaseline.ipynb so results are comparable with AdaBoost)

def my_kfold_indices(n_samples, k=5, shuffle=True, seed=420):
    idxs = np.arange(n_samples)
    if shuffle:
        idxs = np.random.default_rng(seed).permutation(idxs)
    folds = np.array_split(idxs, k)
    for i in range(k):
        val_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        yield train_idx, val_idx


def cross_validate(model_class, X, y, k=5, seed=420):
    X = np.asarray(X)
    y = np.asarray(y)
    scores = []
    for tr, va in my_kfold_indices(len(y), k=k, seed=seed):
        model = model_class()
        model.fit(X[tr], y[tr])
        scores.append(f1_score(y[va], model.predict(X[va]), pos_label="Dropout"))
    return scores


# hyperparameter grid (3 x 3 x 3 x 2 = 54 combinations, each with 5-fold CV)
PARAM_GRID = {
    "n_estimators": [50, 100, 200],
    "max_depth": [2, 3, 4],
    "learning_rate": [0.05, 0.1, 0.3],
    "reg_lambda": [1.0, 5.0],
}
FIXED_PARAMS = {"subsample": 0.8, "colsample_bytree": 0.8, "random_state": 68}

DATASET_PATH = "Processed_Datasets/"
XGBOOST_PATH = "Models/XGBoost_Models/"

DATASETS = [
    ("3rd sem onwards", DATASET_PATH + "for_3rd_sem_onwards.csv", XGBOOST_PATH + "xgboost_3rdsem.joblib"),
    ("2nd sem", DATASET_PATH + "for_2nd_sem.csv", XGBOOST_PATH + "xgboost_2ndsem.joblib"),
    ("1st sem", DATASET_PATH + "for_1st_sem.csv", XGBOOST_PATH + "xgboost_1stsem.joblib"),
]


def train_one(name, csv_path, model_path):
    print(f"\n==================== {name} ({csv_path}) ====================")
    df = pd.read_csv(csv_path)
    X = df.drop(columns=["Target"])
    y = df["Target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=67, stratify=y
    )

    keys = list(PARAM_GRID)
    best_mean, best_params = -1, None
    for values in product(*PARAM_GRID.values()):
        params = dict(zip(keys, values))
        scores = cross_validate(
            lambda: MyXGBoostClassifier(**params, **FIXED_PARAMS), X_train, y_train, k=5
        )
        mean = np.mean(scores)
        if mean > best_mean:
            best_mean, best_params = mean, params
            print(f"  new best CV F1 = {mean:.4f}  {params}")

    print(f"Highest Mean CV F1 = {best_mean:.4f} with config: {best_params}")

    model = MyXGBoostClassifier(**best_params, **FIXED_PARAMS)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("Test F1 (Dropout):", f1_score(y_test, y_pred, pos_label="Dropout"))
    print("Test Accuracy:   ", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    top = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("Top 10 features by gain:")
    print(top.head(10).to_string())

    joblib.dump(model, model_path)
    print(f"Saved -> {model_path}")
    return model


if __name__ == "__main__":
    os.makedirs(XGBOOST_PATH, exist_ok=True)
    for name, csv_path, model_path in DATASETS:
        train_one(name, csv_path, model_path)
