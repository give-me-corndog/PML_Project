"""Soft-margin kernel SVM (RBF kernel) implemented from scratch.

The dual problem
    max_a  sum_i a_i - 1/2 sum_ij a_i a_j y_i y_j K(x_i, x_j)
    s.t.   0 <= a_i <= C,   sum_i a_i y_i = 0
is solved with SMO: repeatedly pick two multipliers (working set chosen by the second-order rule of
Fan, Chen & Lin, 2005, as in LIBSVM) and optimise just that pair analytically.

Decision function:  f(x) = sum_i a_i y_i K(x_i, x) - rho,  label = Dropout if f > 0.

sklearn is used only for helpers: base classes, input validation, OneHotEncoder and StandardScaler.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

TAU = 1e-12


def rbf_kernel(A, B, gamma):
    sq = (A * A).sum(axis=1)[:, None] + (B * B).sum(axis=1)[None, :] - 2.0 * (A @ B.T)
    np.maximum(sq, 0.0, out=sq)
    return np.exp(-gamma * sq)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def smo(Q, y, C, tol=1e-3, max_iter=200_000):
    """Solve the dual for Q = (y y^T) * K. Returns (alpha, rho, n_iter)."""
    n = len(y)
    alpha = np.zeros(n)
    G = -np.ones(n)               # gradient of the dual objective
    diag = np.diag(Q).copy()      # Q_ii = K_ii because y_i^2 = 1
    pos = y > 0
    it = 0
    while it < max_iter:
        score = -y * G
        up = (pos & (alpha < C)) | (~pos & (alpha > 0))
        low = (~pos & (alpha < C)) | (pos & (alpha > 0))
        if not up.any() or not low.any():
            break
        up_idx = np.flatnonzero(up)
        i = up_idx[np.argmax(score[up_idx])]
        g_max = score[i]
        low_idx = np.flatnonzero(low)
        g_min = score[low_idx].min()
        if g_max - g_min < tol:   # KKT violation below tolerance: converged
            break

        # second-order choice of j: largest decrease of the dual along the pair (i, j)
        cand = low_idx[score[low_idx] < g_max]
        if cand.size:
            b = g_max - score[cand]
            a_it = np.maximum(diag[i] + diag[cand] - 2.0 * Q[i, cand], TAU)
            j = cand[np.argmin(-(b * b) / a_it)]
        else:
            j = low_idx[np.argmin(score[low_idx])]

        ai_old, aj_old = alpha[i], alpha[j]
        if y[i] != y[j]:
            quad = max(Q[i, i] + Q[j, j] + 2.0 * Q[i, j], TAU)
            delta = (-G[i] - G[j]) / quad
            diff = ai_old - aj_old
            ai, aj = ai_old + delta, aj_old + delta
            if diff > 0:
                if aj < 0:
                    aj, ai = 0.0, diff
            else:
                if ai < 0:
                    ai, aj = 0.0, -diff
            if diff > 0 and ai > C:       # keep both in [0, C] and the difference fixed
                ai, aj = C, C - diff
            elif diff <= 0 and aj > C:
                aj, ai = C, C + diff
        else:
            quad = max(Q[i, i] + Q[j, j] - 2.0 * Q[i, j], TAU)
            delta = (G[i] - G[j]) / quad
            total = ai_old + aj_old
            ai, aj = ai_old - delta, aj_old + delta
            if total > C:
                if ai > C:
                    ai, aj = C, total - C
            elif aj < 0:
                aj, ai = 0.0, total
            if total > C:
                if aj > C:
                    aj, ai = C, total - C
            elif ai < 0:
                ai, aj = 0.0, total

        alpha[i], alpha[j] = ai, aj
        G += Q[:, i] * (ai - ai_old) + Q[:, j] * (aj - aj_old)
        it += 1

    rho = _calculate_rho(alpha, y, G, C)
    return alpha, rho, it


def _calculate_rho(alpha, y, G, C):
    """Threshold such that f(x_i) = y_i for free support vectors (LIBSVM's rule)."""
    yG = y * G
    free = (alpha > 0) & (alpha < C)
    if free.any():
        return yG[free].mean()
    ub, lb = np.inf, -np.inf
    at_c, at_0 = alpha >= C, alpha <= 0
    ub = min(ub, yG[(at_c & (y < 0)) | (at_0 & (y > 0))].min(initial=np.inf))
    lb = max(lb, yG[(at_c & (y > 0)) | (at_0 & (y < 0))].max(initial=-np.inf))
    return (ub + lb) / 2.0


class MySVMClassifier(ClassifierMixin, BaseEstimator):
    """RBF-kernel SVM trained with SMO.

    Parameters
    ----------
    C : soft-margin penalty
    gamma : multiplier on sklearn's "scale" value 1 / (n_features * Var(Z)) of the RBF width
    tol : SMO stopping tolerance on the KKT violation
    max_iter : SMO iteration cap
    categorical_features : column indices to one-hot encode (integer-coded categories)
    """

    def __init__(self, C=1.0, gamma=1.0, tol=1e-3, max_iter=200_000, categorical_features=None):
        self.C = C
        self.gamma = gamma
        self.tol = tol
        self.max_iter = max_iter
        self.categorical_features = categorical_features

    # --------------------------- preprocessing -------------------------------
    def _make_preprocessor(self, n_features):
        cat = [] if self.categorical_features is None else sorted(int(c) for c in self.categorical_features)
        num = [j for j in range(n_features) if j not in set(cat)]
        transformers = []
        if cat:
            transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat))
        if num:
            transformers.append(("num", StandardScaler(), num))
        return ColumnTransformer(transformers), cat, num

    # --------------------------------- fit ------------------------------------
    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=float)
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError("MySVMClassifier only supports binary classification")
        n, d = X.shape
        self.n_features_in_ = d
        y_pm = np.where(y_enc == 1, 1.0, -1.0)  # +1 = classes_[1]

        self.preprocessor_, _, _ = self._make_preprocessor(d)
        Z = self.preprocessor_.fit_transform(X)

        self.gamma_ = self.gamma / (Z.shape[1] * max(Z.var(), 1e-12))
        K = rbf_kernel(Z, Z, self.gamma_)
        Q = (y_pm[:, None] * y_pm[None, :]) * K
        alpha, rho, n_iter = smo(Q, y_pm, self.C, self.tol, self.max_iter)

        sv = alpha > 1e-8
        self.support_vectors_ = Z[sv]
        self.dual_coef_ = (alpha * y_pm)[sv]
        self.rho_ = rho
        self.n_support_ = int(sv.sum())
        self.n_iter_ = n_iter
        return self

    # ------------------------------- predict ----------------------------------
    def _check(self, X):
        check_is_fitted(self, "dual_coef_")
        X = check_array(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}")
        return X

    def decision_function(self, X):
        """f(x) = sum_i a_i y_i K(x_i, x) - rho; positive means classes_[1]."""
        Z = self.preprocessor_.transform(self._check(X))
        return rbf_kernel(Z, self.support_vectors_, self.gamma_) @ self.dual_coef_ - self.rho_

    def predict_proba(self, X):
        # squashed margin: monotone in f, so ROC AUC is unaffected; not a calibrated probability
        p = sigmoid(self.decision_function(X))
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]
