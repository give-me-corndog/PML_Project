"""CatBoost from scratch, for binary classification (Prokhorenkova et al., 2018).

Categorical features with more than `one_hot_max_size` values use ordered target statistics:
each row is encoded using only the labels of rows before it in a random permutation, so its own
label never leaks in. Trees are oblivious (one split per level), leaves are Newton steps on the
log loss, and rows are re-weighted each round with a Bayesian bootstrap.

Not implemented: ordered boosting, categorical feature combinations and random_strength. Splits
are scored by Newton gain rather than CatBoost's default cosine score.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def ordered_target_stat(codes, y, perm, prior, a):
    """Ordered TS of one categorical column under permutation `perm` (codes = small ints)."""
    n = len(codes)
    c, t = codes[perm], y[perm]
    order = np.lexsort((np.arange(n), c))          # group by category, keep permutation order
    c_s, t_s = c[order], t[order]
    starts = np.r_[0, np.flatnonzero(np.diff(c_s)) + 1]
    group_start = np.repeat(starts, np.diff(np.r_[starts, n]))
    csum = np.cumsum(t_s)
    prev_sum = csum - t_s - np.where(group_start > 0, csum[group_start - 1], 0.0)
    prev_cnt = np.arange(n) - group_start
    out = np.empty(n)
    out[perm[order]] = (prev_sum + a * prior) / (prev_cnt + a)
    return out


class MyCatBoostClassifier(ClassifierMixin, BaseEstimator):
    """Gradient boosting over oblivious trees with ordered target statistics.

    Parameters
    ----------
    n_estimators : int, boosting rounds
    learning_rate : float, shrinkage applied to every tree
    depth : int, depth of each oblivious tree (2^depth leaves)
    l2_leaf_reg : float, L2 penalty on leaf values
    border_count : int, maximum number of split borders per feature
    one_hot_max_size : int, categoricals with at most this many values are split on directly
    n_permutations : int, permutations used for the ordered target statistics
    prior_weight : float, `a` in the TS formula (the prior is the training dropout rate)
    bagging_temperature : float, Bayesian bootstrap strength (0 = off)
    auto_class_weights : None | "Balanced", weight each class by max(count) / count
    categorical_features : column indices of integer-coded categorical features
    random_state : int or None
    """

    def __init__(self, n_estimators=500, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
                 border_count=254, one_hot_max_size=2, n_permutations=4, prior_weight=1.0,
                 bagging_temperature=1.0, auto_class_weights=None, categorical_features=None,
                 random_state=None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.border_count = border_count
        self.one_hot_max_size = one_hot_max_size
        self.n_permutations = n_permutations
        self.prior_weight = prior_weight
        self.bagging_temperature = bagging_temperature
        self.auto_class_weights = auto_class_weights
        self.categorical_features = categorical_features
        self.random_state = random_state

    # --------------------------- target statistics -----------------------------
    def _encode(self, X):
        """Replace TS columns with whole-training-set statistics (used at predict time)."""
        X = X.copy()
        for j, (cats, ts) in self.ts_tables_.items():
            pos = np.searchsorted(cats, X[:, j])
            pos = np.clip(pos, 0, len(cats) - 1)
            seen = cats[pos] == X[:, j]
            X[:, j] = np.where(seen, ts[pos], self.prior_)
        return X

    def _borders(self, values):
        cuts = np.unique(values)
        if len(cuts) > self.border_count:
            cuts = np.unique(np.quantile(values, np.linspace(0, 1, self.border_count)))
        return cuts

    # --------------------------------- fit ------------------------------------
    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=float)
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError("MyCatBoostClassifier only supports binary classification")
        if self.auto_class_weights not in (None, "Balanced"):
            raise ValueError(f"Unknown auto_class_weights {self.auto_class_weights!r}")
        y_enc = y_enc.astype(float)                  # 1 = classes_[1]
        n, d = X.shape
        self.n_features_in_ = d
        rng = np.random.default_rng(self.random_state)

        counts = np.bincount(y_enc.astype(int), minlength=2)
        cw = counts.max() / counts if self.auto_class_weights == "Balanced" else np.ones(2)
        class_w = cw[y_enc.astype(int)]

        # 1. ordered target statistics, one encoded copy of X per permutation
        cat = [] if self.categorical_features is None else sorted(int(c) for c in self.categorical_features)
        self.ts_features_ = [j for j in cat if len(np.unique(X[:, j])) > self.one_hot_max_size]
        self.prior_ = float(y_enc.mean())
        a = self.prior_weight
        encodings = [X.copy() for _ in range(max(1, self.n_permutations))]
        self.ts_tables_ = {}
        for j in self.ts_features_:
            cats, codes = np.unique(X[:, j], return_inverse=True)
            sums = np.bincount(codes, weights=y_enc, minlength=len(cats))
            cnts = np.bincount(codes, minlength=len(cats))
            self.ts_tables_[j] = (cats, (sums + a * self.prior_) / (cnts + a))
            for Xr in encodings:
                Xr[:, j] = ordered_target_stat(codes, y_enc, rng.permutation(n), self.prior_, a)

        # 2. borders per feature (TS borders pooled over the permutations), then bin each copy
        self.borders_ = [self._borders(np.concatenate([Xr[:, j] for Xr in encodings]))
                         if j in self.ts_tables_ else self._borders(X[:, j]) for j in range(d)]
        n_bins = np.array([len(b) + 1 for b in self.borders_])
        binned = [np.column_stack([np.searchsorted(self.borders_[j], Xr[:, j], side="left")
                                   for j in range(d)]) for Xr in encodings]

        # 3. boosting
        p0 = np.clip(np.average(y_enc, weights=class_w), 1e-6, 1 - 1e-6)
        self.base_score_ = float(np.log(p0 / (1 - p0)))
        F = np.full(n, self.base_score_)
        self.trees_ = []
        gain_importance = np.zeros(d)
        lam = self.l2_leaf_reg

        for _ in range(self.n_estimators):
            r = rng.integers(len(binned))
            Xb = binned[r]
            w = class_w
            if self.bagging_temperature > 0:
                w = w * (-np.log(rng.uniform(1e-12, 1.0, n))) ** self.bagging_temperature
            p = sigmoid(F)
            g, h = w * (p - y_enc), w * p * (1 - p)

            leaf = np.zeros(n, dtype=np.int64)
            splits = []
            for level in range(self.depth):
                n_leaves = 1 << level
                G_leaf = np.bincount(leaf, weights=g, minlength=n_leaves)
                H_leaf = np.bincount(leaf, weights=h, minlength=n_leaves)
                parent = np.sum(G_leaf ** 2 / (H_leaf + lam))
                best_gain, best = 1e-12, None
                for j in range(d):
                    nb = n_bins[j]
                    if nb < 3:                    # a single border value: nothing to split on
                        continue
                    key = leaf * nb + Xb[:, j]
                    GL = np.cumsum(np.bincount(key, weights=g, minlength=n_leaves * nb)
                                   .reshape(n_leaves, nb), axis=1)[:, :-1]
                    HL = np.cumsum(np.bincount(key, weights=h, minlength=n_leaves * nb)
                                   .reshape(n_leaves, nb), axis=1)[:, :-1]
                    GR, HR = G_leaf[:, None] - GL, H_leaf[:, None] - HL
                    score = np.sum(GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam), axis=0) - parent
                    k = int(np.argmax(score))
                    if score[k] > best_gain:
                        best_gain, best = score[k], (j, k)
                if best is None:                  # no split improves the loss: shallower tree
                    break
                j, k = best
                gain_importance[j] += best_gain
                splits.append((j, self.borders_[j][k]))
                leaf |= (Xb[:, j] > k).astype(np.int64) << level

            n_leaves = 1 << len(splits)
            G = np.bincount(leaf, weights=g, minlength=n_leaves)
            H = np.bincount(leaf, weights=h, minlength=n_leaves)
            values = -self.learning_rate * G / (H + lam)
            feats = np.array([s[0] for s in splits], dtype=np.int64)
            thrs = np.array([s[1] for s in splits], dtype=float)
            self.trees_.append((feats, thrs, values))
            F += values[leaf]

        total = gain_importance.sum()
        self.feature_importances_ = gain_importance / total if total > 0 else gain_importance
        return self

    # ------------------------------- predict ----------------------------------
    def decision_function(self, X):
        """Log-odds of classes_[1]."""
        check_is_fitted(self, "trees_")
        X = check_array(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}")
        Xe = self._encode(X)
        F = np.full(X.shape[0], self.base_score_)
        for feats, thrs, values in self.trees_:
            idx = np.zeros(X.shape[0], dtype=np.int64)
            for level, (j, t) in enumerate(zip(feats, thrs)):
                idx |= (Xe[:, j] > t).astype(np.int64) << level
            F += values[idx]
        return F

    def predict_proba(self, X):
        p = sigmoid(self.decision_function(X))
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]
