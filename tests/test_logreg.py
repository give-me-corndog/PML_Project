import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression

from src.logreg import MyLogisticRegression


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    n = 400
    X = rng.normal(0, 1, (n, 4)) * [1, 5, 1, 1] + [0, 10, 0, 0]   # mixed scales
    cat = rng.integers(0, 3, n)                                    # categorical code column
    logit = 1.5 * X[:, 0] - 0.3 * (X[:, 1] - 10) + 1.2 * (cat == 2) - 0.5
    y = np.where(rng.uniform(size=n) < 1 / (1 + np.exp(-logit)), "Dropout", "Graduate")
    return np.column_stack([X, cat]).astype(float), y


@pytest.mark.parametrize("lam,cw", [(1.0, None), (0.1, "balanced"), (10.0, None)])
def test_matches_sklearn(toy, lam, cw):
    X, y = toy
    m = MyLogisticRegression(reg_lambda=lam, class_weight=cw, categorical_features=[4]).fit(X, y)
    Z = m._transform(X)
    sk = LogisticRegression(C=1 / lam, class_weight=cw, max_iter=10000, tol=1e-10).fit(Z, y)
    np.testing.assert_allclose(m.coef_, sk.coef_[0], atol=1e-4)
    np.testing.assert_allclose(m.intercept_, sk.intercept_[0], atol=1e-4)


def test_gradient_descent_reaches_newton_optimum(toy):
    X, y = toy
    newton = MyLogisticRegression(categorical_features=[4]).fit(X, y)
    gd = MyLogisticRegression(solver="gd", learning_rate=1.0, max_iter=20000, tol=1e-9,
                              categorical_features=[4]).fit(X, y)
    np.testing.assert_allclose(gd.predict_proba(X), newton.predict_proba(X), atol=1e-3)


def test_newton_loss_never_increases(toy):
    X, y = toy
    m = MyLogisticRegression(reg_lambda=0.01, categorical_features=[4]).fit(X, y)
    assert np.all(np.diff(m.loss_history_) <= 1e-9)
    assert m.n_iter_ < 50


def test_balanced_weights_raise_minority_recall(toy):
    X, y = toy
    minority = min(set(y), key=lambda c: (y == c).sum())
    plain = MyLogisticRegression(categorical_features=[4]).fit(X, y)
    bal = MyLogisticRegression(class_weight="balanced", categorical_features=[4]).fit(X, y)
    rec = lambda m: (m.predict(X)[y == minority] == minority).mean()
    assert rec(bal) >= rec(plain)


def test_proba_and_contributions(toy):
    X, y = toy
    m = MyLogisticRegression(categorical_features=[4]).fit(X, y)
    P = m.predict_proba(X[:10])
    assert P.shape == (10, 2)
    np.testing.assert_allclose(P.sum(axis=1), 1.0)
    np.testing.assert_array_equal(m.predict(X[:10]), m.classes_[(P[:, 1] > 0.5).astype(int)])
    C = m.feature_contributions(X[:10])
    assert C.shape == (10, 5)
    # contributions plus the intercept add up to the log-odds
    np.testing.assert_allclose(C.sum(axis=1) + m.intercept_, m.decision_function(X[:10]))
    # the strong feature dominates the pure-noise one
    assert np.abs(C[:, 0]).mean() > np.abs(C[:, 3]).mean()


def test_unseen_category_and_constant_column(toy):
    X, y = toy
    X = X.copy()
    X[:, 2] = 7.0                                   # constant numeric column
    m = MyLogisticRegression(categorical_features=[4]).fit(X, y)
    assert np.all(np.isfinite(m.coef_))
    weird = np.array([[0.0, 10.0, 7.0, 0.0, 99.0]])  # category 99 never seen in training
    assert m.predict(weird).shape == (1,)


def test_clone_and_pickle_roundtrip(toy):
    X, y = toy
    m = MyLogisticRegression(reg_lambda=0.5, class_weight="balanced", categorical_features=[4])
    assert clone(m).get_params() == m.get_params()
    m.fit(X, y)
    m2 = pickle.loads(pickle.dumps(m))
    np.testing.assert_allclose(m2.predict_proba(X), m.predict_proba(X))


def test_bad_inputs_raise(toy):
    X, y = toy
    m = MyLogisticRegression().fit(X, y)
    with pytest.raises(ValueError):
        m.predict(X[:, :3])
    with pytest.raises(ValueError):
        MyLogisticRegression(reg_lambda=0).fit(X, y)
    with pytest.raises(ValueError):
        MyLogisticRegression(solver="sgd").fit(X, y)
