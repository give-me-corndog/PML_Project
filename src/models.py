"""Custom tree models, moved out of the notebooks so plain scripts and the API can load them.

`MyDecisionTree` is the RandomForest.ipynb version. It is a superset of the one in
AdaBoost_and_TreeBaseline.ipynb (it adds `max_features` / `random_state`, which default to
the old behaviour), so it can unpickle and predict with both the AdaBoost and the RF joblibs.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted


class TreeNode:
    def __init__(self, feature=None, key=None, is_cat=False, left=None, right=None, value=None):
        self.feature = feature
        self.key = key
        self.is_cat = is_cat
        self.left = left
        self.right = right
        self.value = value  # class probability vector (leaves only)

    def is_leaf(self):
        return self.value is not None


def weighted_gini(class_weights):
    total = class_weights.sum()
    if total <= 0:
        return 0.0
    p = class_weights / total
    return 1.0 - np.sum(p ** 2)


def split_scores(left, total):
    right = total - left
    wl, wr = left.sum(axis=1), right.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        impl = np.where(wl > 0, wl - (left ** 2).sum(axis=1) / wl, 0.0)
        impr = np.where(wr > 0, wr - (right ** 2).sum(axis=1) / wr, 0.0)
    return (impl + impr) / total.sum()


class MyDecisionTree(ClassifierMixin, BaseEstimator):

    def __init__(self, max_depth=None, min_samples_split=2,
                 categorical_features=None,
                 max_features=None, random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.categorical_features = categorical_features
        self.max_features = max_features
        self.random_state = random_state

    def __setstate__(self, state):
        # trees pickled from the AdaBoost notebook predate max_features / random_state
        state.setdefault("max_features", None)
        state.setdefault("random_state", None)
        super().__setstate__(state)

    # --------------------------- input handling ------------------------------
    def _resolve_cat_mask(self, n_features, columns):
        mask = np.zeros(n_features, dtype=bool)
        cf = self.categorical_features

        if cf is None or len(cf) == 0:
            return mask
        cf = np.asarray(cf)
        if cf.dtype == bool:
            if len(cf) != n_features:
                raise ValueError("Boolean categorical_features must have length n_features")
            return cf.copy()
        if cf.dtype.kind in "iu":
            mask[cf] = True
            return mask
        cols = list(columns)
        for name in cf:
            if name not in cols:
                raise ValueError(f"Unknown column in categorical_features: {name!r}")
            mask[cols.index(name)] = True
        return mask

    def _resolve_max_features(self, n_features):
        mf = self.max_features
        if mf is None:
            return n_features
        if mf == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if mf == "log2":
            return max(1, int(np.log2(n_features)))
        if isinstance(mf, float):  # fraction of features
            return max(1, int(mf * n_features))
        return min(int(mf), n_features)

    def _encode(self, X):
        # numeric columns -> float, categorical columns -> integer code (unseen -> -1, goes right)
        out = np.empty(X.shape, dtype=float)
        for j in range(X.shape[1]):
            col = X[:, j]
            if self.cat_mask_[j]:
                lookup = self.category_codes_[j]
                out[:, j] = [lookup.get(v, -1) for v in col]
            else:
                out[:, j] = col.astype(float)
        return out

    # ------------------------------- fit --------------------------------------
    def fit(self, X, y, sample_weight=None):
        columns = getattr(X, "columns", None)
        X, y = check_X_y(X, y, dtype=None)
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        self.n_features_in_ = X.shape[1]

        self.cat_mask_ = self._resolve_cat_mask(X.shape[1], columns)
        self.category_codes_ = {}
        self.category_labels_ = {}
        for j in np.where(self.cat_mask_)[0]:
            uniq = np.unique(X[:, j])
            self.category_labels_[j] = list(uniq)
            self.category_codes_[j] = {v: i for i, v in enumerate(uniq)}
        Xe = self._encode(X)
        self.max_features_ = self._resolve_max_features(X.shape[1])
        self.rng_ = np.random.default_rng(self.random_state)

        if sample_weight is None:
            w = np.ones(len(y), dtype=float)
        else:
            w = np.asarray(sample_weight, dtype=float)
            if w.shape != (len(y),):
                raise ValueError("sample_weight must have shape (n_samples,)")

        self.split_num_ = 0
        self.root_ = self._grow(Xe, y_enc, w, depth=0)
        return self

    def _class_weights(self, y, w):
        return np.bincount(y, weights=w, minlength=self.n_classes_)

    def _make_leaf(self, y, w):
        cw = self._class_weights(y, w)
        total = cw.sum()
        proba = cw / total if total > 0 else np.full(self.n_classes_, 1 / self.n_classes_)
        return TreeNode(value=proba)

    def _best_split(self, X, y, w):
        n, d = X.shape
        K = self.n_classes_
        onehot = np.zeros((n, K))
        onehot[np.arange(n), y] = w
        total = onehot.sum(axis=0)

        best_gini, best_feat, best_key = np.inf, None, None
        # random forest: only check a random subset of features at each split
        feats = (self.rng_.choice(d, self.max_features_, replace=False)
                 if self.max_features_ < d else range(d))
        for j in feats:
            if self.cat_mask_[j]:
                cats, inv = np.unique(X[:, j], return_inverse=True)
                if len(cats) < 2:
                    continue
                cw = np.zeros((len(cats), K))
                np.add.at(cw, inv, onehot)

                if K == 2:
                    tot_c = cw.sum(axis=1)
                    ratio = np.divide(cw[:, 1], tot_c, out=np.zeros(len(cats)), where=tot_c > 0)
                    order = np.argsort(ratio, kind="stable")
                    left = np.cumsum(cw[order], axis=0)[:-1]
                    g = split_scores(left, total)
                    i = np.argmin(g)
                    key = frozenset(cats[order[:i + 1]])
                else:
                    g = split_scores(cw, total)
                    i = np.argmin(g)
                    key = frozenset([cats[i]])

                if g[i] < best_gini:
                    best_gini, best_feat, best_key = g[i], j, key
            else:
                order = np.argsort(X[:, j], kind="stable")
                xs = X[order, j]
                valid = xs[:-1] < xs[1:]
                if not valid.any():
                    continue
                left = np.cumsum(onehot[order], axis=0)[:-1][valid]
                g = split_scores(left, total)
                i = np.argmin(g)
                if g[i] < best_gini:
                    best_gini, best_feat = g[i], j
                    best_key = (xs[:-1][valid][i] + xs[1:][valid][i]) / 2
        return best_feat, best_key

    def _left_mask(self, col, key, is_cat):
        if is_cat:
            return np.isin(col, list(key))
        return col <= key

    def _grow(self, X, y, w, depth):
        if (len(np.unique(y)) == 1
                or len(y) < self.min_samples_split
                or (self.max_depth is not None and depth >= self.max_depth)
                or w.sum() <= 0):
            return self._make_leaf(y, w)

        feat, key = self._best_split(X, y, w)
        if feat is None:
            return self._make_leaf(y, w)

        is_cat = bool(self.cat_mask_[feat])
        left_idxs = self._left_mask(X[:, feat], key, is_cat)

        left = self._grow(X[left_idxs], y[left_idxs], w[left_idxs], depth + 1)
        right = self._grow(X[~left_idxs], y[~left_idxs], w[~left_idxs], depth + 1)
        return TreeNode(feature=feat, key=key, is_cat=is_cat, left=left, right=right)

    # ----------------------------- predict ------------------------------------
    def predict_proba(self, X):
        check_is_fitted(self, "root_")
        X = check_array(X, dtype=None)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}")
        Xe = self._encode(X)
        return np.array([self._predict_one(x, self.root_) for x in Xe])

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def decision_path_features(self, x):
        """Features used on the root-to-leaf path for one (raw) row."""
        xe = self._encode(np.asarray(x, dtype=object).reshape(1, -1))[0]
        node, feats = self.root_, []
        while not node.is_leaf():
            feats.append(node.feature)
            go_left = (xe[node.feature] in node.key) if node.is_cat else (xe[node.feature] <= node.key)
            node = node.left if go_left else node.right
        return feats

    def _predict_one(self, x, node):
        while not node.is_leaf():
            if node.is_cat:
                go_left = x[node.feature] in node.key
            else:
                go_left = x[node.feature] <= node.key
            node = node.left if go_left else node.right
        return node.value


class MyRandomForest(ClassifierMixin, BaseEstimator):

    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2,
                 max_features="sqrt", bootstrap=True, categorical_features=None, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.categorical_features = categorical_features
        self.random_state = random_state

    def fit(self, X, y):
        columns = getattr(X, "columns", None)
        X, y = check_X_y(X, y, dtype=None)
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        cat_mask = MyDecisionTree(categorical_features=self.categorical_features)._resolve_cat_mask(
            X.shape[1], columns)

        rng = np.random.default_rng(self.random_state)
        n = len(y)
        self.estimators_ = []
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, n) if self.bootstrap else np.arange(n)
            tree = MyDecisionTree(max_depth=self.max_depth, min_samples_split=self.min_samples_split,
                                  categorical_features=cat_mask, max_features=self.max_features,
                                  random_state=int(rng.integers(2**31 - 1)))
            self.estimators_.append(tree.fit(X[idx], y[idx]))
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "estimators_")
        X = check_array(X, dtype=None)
        proba = np.zeros((X.shape[0], len(self.classes_)))
        for tree in self.estimators_:
            cols = np.searchsorted(self.classes_, tree.classes_)
            proba[:, cols] += tree.predict_proba(X)
        return proba / len(self.estimators_)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
