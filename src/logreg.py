"""Logistic regression implemented from scratch (binary, L2-regularised). Baseline model.

Model:      P(y = 1 | x) = sigmoid(w . z + b),  z = preprocessed x
Loss:       L(w, b) = - sum_i s_i [ y_i log p_i + (1 - y_i) log(1 - p_i) ]  +  (lambda / 2) ||w||^2
            (s_i = sample weight; the intercept b is not penalised)
Gradient:   dL/dw = Z^T (s * (p - y)) + lambda * w
Hessian:    d2L/dw2 = Z^T diag(s * p * (1 - p)) Z + lambda * I

Two solvers, which reach the same optimum (the loss is convex):
    "newton"  Newton's method (a.k.a. IRLS): w <- w - H^-1 g, with step halving if the loss rises.
              Converges in ~10 iterations here. The default.
    "gd"      Plain batch gradient descent on the mean loss. Slower; kept for comparison and teaching.

Preprocessing, also from scratch:
    categorical columns -> one-hot (categories seen in training; an unseen category gives all zeros)
    numeric columns     -> standardised with the training mean and standard deviation
Logistic regression is linear in its inputs, so integer category codes (e.g. Course = 9254) must be
one-hot encoded, and standardising puts every numeric feature on the same scale for the L2 penalty.

lambda here matches scikit-learn's C as lambda = 1 / C, so results can be checked against
sklearn.linear_model.LogisticRegression.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


class MyLogisticRegression(ClassifierMixin, BaseEstimator):
    """L2-regularised logistic regression.

    Parameters
    ----------
    reg_lambda : float > 0, L2 penalty strength (= 1 / C in scikit-learn)
    class_weight : None | "balanced", "balanced" weights each class by n / (2 * n_class)
    solver : "newton" | "gd"
    max_iter : int, iteration cap (Newton steps or gradient-descent steps)
    tol : float, stop when the largest change in any weight is below this
    learning_rate : float, gradient-descent step size (solver="gd" only)
    categorical_features : column indices to one-hot encode (integer-coded categories)
    """

    def __init__(self, reg_lambda=1.0, class_weight=None, solver="newton", max_iter=100,
                 tol=1e-6, learning_rate=0.5, categorical_features=None):
        self.reg_lambda = reg_lambda
        self.class_weight = class_weight
        self.solver = solver
        self.max_iter = max_iter
        self.tol = tol
        self.learning_rate = learning_rate
        self.categorical_features = categorical_features

    # --------------------------- preprocessing -------------------------------
    def _fit_preprocessing(self, X):
        d = X.shape[1]
        cat = set() if self.categorical_features is None else {int(c) for c in self.categorical_features}
        self.cat_cols_ = sorted(cat)
        self.num_cols_ = [j for j in range(d) if j not in cat]
        self.categories_ = {j: np.unique(X[:, j]) for j in self.cat_cols_}
        self.mean_ = X[:, self.num_cols_].mean(axis=0)
        std = X[:, self.num_cols_].std(axis=0)
        self.std_ = np.where(std > 0, std, 1.0)  # constant column: leave it unscaled

        # which original feature each design-matrix column came from (for contributions)
        source = []
        for j in self.cat_cols_:
            source += [j] * len(self.categories_[j])
        source += self.num_cols_
        self.column_source_ = np.asarray(source)

    def _transform(self, X):
        parts = [(X[:, [j]] == self.categories_[j][None, :]).astype(float) for j in self.cat_cols_]
        parts.append((X[:, self.num_cols_] - self.mean_) / self.std_)
        return np.hstack(parts)

    # ------------------------------ loss -------------------------------------
    def _loss(self, Z, y, s, w, b):
        p = np.clip(sigmoid(Z @ w + b), 1e-12, 1 - 1e-12)
        return -np.sum(s * (y * np.log(p) + (1 - y) * np.log(1 - p))) + 0.5 * self.reg_lambda * w @ w

    # ------------------------------ solvers ----------------------------------
    def _newton(self, Z, y, s):
        n, m = Z.shape
        A = np.hstack([Z, np.ones((n, 1))])        # last column = intercept
        theta = np.zeros(m + 1)
        penalty = np.full(m + 1, self.reg_lambda)
        penalty[-1] = 0.0                          # don't penalise the intercept
        loss = self._loss(Z, y, s, theta[:-1], theta[-1])
        self.loss_history_ = [loss]

        for it in range(1, self.max_iter + 1):
            p = sigmoid(A @ theta)
            grad = A.T @ (s * (p - y)) + penalty * theta
            H = (A * (s * p * (1 - p))[:, None]).T @ A + np.diag(penalty)
            step = np.linalg.solve(H, grad)

            # step halving: Newton can overshoot far from the optimum
            t = 1.0
            while True:
                new = theta - t * step
                new_loss = self._loss(Z, y, s, new[:-1], new[-1])
                if new_loss <= loss or t < 1e-8:
                    break
                t *= 0.5
            change = np.max(np.abs(new - theta))
            theta, loss = new, new_loss
            self.loss_history_.append(loss)
            if change < self.tol:
                break
        self.n_iter_ = it
        return theta[:-1], theta[-1]

    def _gd(self, Z, y, s):
        n, m = Z.shape
        w, b = np.zeros(m), 0.0
        S = s.sum()
        self.loss_history_ = [self._loss(Z, y, s, w, b)]
        for it in range(1, self.max_iter + 1):
            p = sigmoid(Z @ w + b)
            r = s * (p - y)
            gw = (Z.T @ r + self.reg_lambda * w) / S   # gradient of the loss divided by total weight
            gb = r.sum() / S
            w -= self.learning_rate * gw
            b -= self.learning_rate * gb
            if it % 50 == 0:
                self.loss_history_.append(self._loss(Z, y, s, w, b))
            if max(np.max(np.abs(self.learning_rate * gw)), abs(self.learning_rate * gb)) < self.tol:
                break
        self.n_iter_ = it
        return w, b

    # --------------------------------- fit ------------------------------------
    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=float)
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError("MyLogisticRegression only supports binary classification")
        if self.reg_lambda <= 0:
            raise ValueError("reg_lambda must be > 0")
        self.n_features_in_ = X.shape[1]
        y01 = y_enc.astype(float)                  # 1 = classes_[1]

        if self.class_weight is None:
            s = np.ones(len(y01))
        elif self.class_weight == "balanced":
            counts = np.bincount(y_enc, minlength=2)
            s = (len(y01) / (2.0 * counts))[y_enc]
        else:
            raise ValueError(f"Unknown class_weight {self.class_weight!r}")

        self._fit_preprocessing(X)
        Z = self._transform(X)
        if self.solver == "newton":
            self.coef_, self.intercept_ = self._newton(Z, y01, s)
        elif self.solver == "gd":
            self.coef_, self.intercept_ = self._gd(Z, y01, s)
        else:
            raise ValueError(f"Unknown solver {self.solver!r}")
        return self

    # ------------------------------- predict ----------------------------------
    def _check(self, X):
        check_is_fitted(self, "coef_")
        X = check_array(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}")
        return X

    def decision_function(self, X):
        """Log-odds of classes_[1]."""
        return self._transform(self._check(X)) @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        p = sigmoid(self.decision_function(X))
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]

    def feature_contributions(self, X):
        """Per-original-feature log-odds contribution sum_k w_k * z_k (toward classes_[1]).

        For a numeric feature this is w_j * (x_j - mean_j) / std_j, i.e. relative to the average
        training student; for a categorical feature it is the weight of the student's category.
        Returns an array of shape (n_samples, n_features_in_).
        """
        Z = self._transform(self._check(X))
        per_col = Z * self.coef_
        out = np.zeros((Z.shape[0], self.n_features_in_))
        np.add.at(out.T, self.column_source_, per_col.T)
        return out
