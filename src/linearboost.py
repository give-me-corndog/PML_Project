"""LinearBoost implemented from scratch.

LinearBoost (Keshavarz & Rawassizadeh, 2024) is AdaBoost (SAMME, binary) whose weak learner is
SEFR, a linear classifier that trains in one pass over the data. Both are written by hand here.
sklearn is used only for helpers: estimator base classes and input validation, and the
OneHotEncoder / MinMaxScaler / QuantileTransformer preprocessing.

SEFR (Rawassizadeh et al., 2020), weighted version, for non-negative features x in [0, 1]:
    mu+_j, mu-_j  = sample-weighted mean of feature j over the positive / negative class
    w_j           = (mu+_j - mu-_j) / (mu+_j + mu-_j)
    s(x)          = w . x
    b             = (W- * mean(s | +) + W+ * mean(s | -)) / (W+ + W-)   (W = total class weight)
    h(x)          = +1 if s(x) > b else -1
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, QuantileTransformer
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

EPS = 1e-10


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


class SEFR(ClassifierMixin, BaseEstimator):
    """Binary SEFR on non-negative features. Labels must be in {-1, +1} for `fit_signed`."""

    def fit_signed(self, Z, y_pm, sample_weight):
        pos = y_pm > 0
        w = sample_weight
        Wp, Wn = w[pos].sum(), w[~pos].sum()
        if Wp <= 0 or Wn <= 0:
            raise ValueError("SEFR needs weight on both classes")
        mu_p = w[pos] @ Z[pos] / Wp
        mu_n = w[~pos] @ Z[~pos] / Wn
        self.coef_ = (mu_p - mu_n) / (mu_p + mu_n + EPS)

        s = Z @ self.coef_
        mean_sp = w[pos] @ s[pos] / Wp
        mean_sn = w[~pos] @ s[~pos] / Wn
        self.intercept_ = (Wn * mean_sp + Wp * mean_sn) / (Wp + Wn)
        return self

    def score_samples(self, Z):
        return Z @ self.coef_ - self.intercept_

    def predict_signed(self, Z):
        return np.where(self.score_samples(Z) > 0, 1.0, -1.0)

    # plain sklearn-style API, for using SEFR on its own
    def fit(self, X, y, sample_weight=None):
        X, y = check_X_y(X, y, dtype=float)
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError("SEFR only supports binary classification")
        if X.min() < 0:
            raise ValueError("SEFR needs non-negative features (scale them to [0, 1] first)")
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        return self.fit_signed(X, np.where(y_enc == 1, 1.0, -1.0), w)

    def predict(self, X):
        check_is_fitted(self, "coef_")
        X = check_array(X, dtype=float)
        return self.classes_[(self.predict_signed(X) > 0).astype(int)]


class MyLinearBoostClassifier(ClassifierMixin, BaseEstimator):
    """AdaBoost-SAMME over SEFR weak learners.

    Parameters
    ----------
    n_estimators : int, maximum number of boosting rounds
    learning_rate : float, shrinks each learner's weight alpha
    scaler : "minmax" | "quantile", how numeric features are mapped into [0, 1]
    categorical_features : column indices to one-hot encode (integer-coded categories)
    """

    def __init__(self, n_estimators=200, learning_rate=0.5, scaler="minmax",
                 categorical_features=None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.scaler = scaler
        self.categorical_features = categorical_features

    # --------------------------- preprocessing -------------------------------
    def _make_preprocessor(self, n_samples, n_features):
        cat = [] if self.categorical_features is None else sorted(int(c) for c in self.categorical_features)
        num = [j for j in range(n_features) if j not in set(cat)]
        if self.scaler == "minmax":
            num_tf = MinMaxScaler()
        elif self.scaler == "quantile":
            num_tf = QuantileTransformer(n_quantiles=min(1000, n_samples), output_distribution="uniform")
        else:
            raise ValueError(f"Unknown scaler {self.scaler!r}")
        transformers = []
        if cat:
            transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat))
        if num:
            transformers.append(("num", num_tf, num))
        return ColumnTransformer(transformers), cat, num

    def _transform(self, X):
        # clip so unseen out-of-range values keep SEFR's non-negativity assumption
        return np.clip(self.preprocessor_.transform(X), 0.0, 1.0)

    # --------------------------------- fit ------------------------------------
    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=float)
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError("MyLinearBoostClassifier only supports binary classification")
        n, d = X.shape
        self.n_features_in_ = d
        y_pm = np.where(y_enc == 1, 1.0, -1.0)  # +1 = classes_[1]

        self.preprocessor_, cat, num = self._make_preprocessor(n, d)
        self.preprocessor_.fit(X)
        Z = self._transform(X)

        # which original feature each transformed column came from (for contributions)
        source = []
        if cat:
            enc = self.preprocessor_.named_transformers_["cat"]
            for j, cats in zip(cat, enc.categories_):
                source += [j] * len(cats)
        source += num
        self.column_source_ = np.asarray(source)

        w = np.full(n, 1.0 / n)
        self.estimators_, self.estimator_weights_, self.estimator_errors_ = [], [], []
        for _ in range(self.n_estimators):
            learner = SEFR().fit_signed(Z, y_pm, w)
            miss = learner.predict_signed(Z) != y_pm
            err = w[miss].sum() / w.sum()

            if err <= 0:  # perfect learner: keep it and stop
                self.estimators_.append(learner)
                self.estimator_weights_.append(1.0)
                self.estimator_errors_.append(0.0)
                break
            if err >= 0.5:  # no better than chance on the current weights: stop
                if not self.estimators_:
                    self.estimators_.append(learner)
                    self.estimator_weights_.append(1.0)
                    self.estimator_errors_.append(err)
                break

            alpha = self.learning_rate * np.log((1.0 - err) / err)
            self.estimators_.append(learner)
            self.estimator_weights_.append(alpha)
            self.estimator_errors_.append(err)

            w = w * np.exp(alpha * miss)  # up-weight the mistakes
            w /= w.sum()

        self.estimator_weights_ = np.asarray(self.estimator_weights_)
        self.estimator_errors_ = np.asarray(self.estimator_errors_)
        # alpha-weighted sum of the linear weights, used for per-feature contributions
        self.combined_coef_ = sum(a * e.coef_ for a, e in zip(self.estimator_weights_, self.estimators_))
        return self

    # ------------------------------- predict ----------------------------------
    def _check(self, X):
        check_is_fitted(self, "estimators_")
        X = check_array(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}")
        return X

    def decision_function(self, X):
        """F(x) = sum_m alpha_m * h_m(x); positive means classes_[1]."""
        Z = self._transform(self._check(X))
        F = np.zeros(Z.shape[0])
        for alpha, learner in zip(self.estimator_weights_, self.estimators_):
            F += alpha * learner.predict_signed(Z)
        return F

    def predict_proba(self, X):
        # AdaBoost's F estimates half the log-odds (Friedman, Hastie & Tibshirani, 2000)
        p = sigmoid(2.0 * self.decision_function(X))
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]

    def feature_contributions(self, X):
        """Per-original-feature linear evidence sum_m alpha_m * w_mj * z_j (toward classes_[1]).

        Returns an array of shape (n_samples, n_features_in_).
        """
        Z = self._transform(self._check(X))
        per_col = Z * self.combined_coef_
        out = np.zeros((Z.shape[0], self.n_features_in_))
        np.add.at(out.T, self.column_source_, per_col.T)
        return out
