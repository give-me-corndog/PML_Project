import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.svm import SVC

from src.svm import MySVMClassifier, smo, rbf_kernel


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    n = 300
    X = rng.normal(size=(n, 4))
    cat = rng.integers(0, 3, n).astype(float)
    score = X[:, 0] * X[:, 1] + 0.5 * (cat == 2)
    y = np.where(score > 0, "Dropout", "Graduate")
    return np.column_stack([X, cat]), y


def test_smo_satisfies_dual_constraints(toy):
    X, y = toy
    yy = np.where(y == "Dropout", 1.0, -1.0)
    K = rbf_kernel(X, X, 0.5)
    alpha, rho, _ = smo((yy[:, None] * yy[None, :]) * K, yy, C=1.0)
    assert np.all((alpha >= -1e-9) & (alpha <= 1 + 1e-9))
    assert abs(alpha @ yy) < 1e-6          # equality constraint sum a_i y_i = 0


def test_fits_nonlinear_data(toy):
    X, y = toy
    m = MySVMClassifier(C=10, gamma=1.0, categorical_features=[4]).fit(X, y)
    assert (m.predict(X) == y).mean() > 0.85


def test_agrees_with_sklearn_svc(toy):
    X, y = toy
    m = MySVMClassifier(C=1.0, gamma=1.0, tol=1e-4, categorical_features=[4]).fit(X, y)
    Z = m.preprocessor_.transform(X)
    ref = SVC(C=1.0, kernel="rbf", gamma=m.gamma_, tol=1e-4).fit(Z, y)
    assert (m.predict(X) == ref.predict(Z)).mean() > 0.97


def test_proba_shape_and_threshold(toy):
    X, y = toy
    m = MySVMClassifier(C=1.0, categorical_features=[4]).fit(X, y)
    P = m.predict_proba(X[:10])
    assert P.shape == (10, 2)
    np.testing.assert_allclose(P.sum(axis=1), 1.0)
    np.testing.assert_array_equal(m.predict(X[:10]), m.classes_[(P[:, 1] > 0.5).astype(int)])


def test_clone_pickle_and_unseen_category(toy):
    X, y = toy
    m = MySVMClassifier(C=1.0, categorical_features=[4])
    assert clone(m).get_params() == m.get_params()
    m.fit(X, y)
    m2 = pickle.loads(pickle.dumps(m))
    np.testing.assert_allclose(m2.decision_function(X), m.decision_function(X))
    weird = np.array([[0.0, 0.0, 0.0, 0.0, 99.0]])
    assert m.predict(weird).shape == (1,)


def test_wrong_feature_count_raises(toy):
    X, y = toy
    m = MySVMClassifier(C=1.0, categorical_features=[4]).fit(X, y)
    with pytest.raises(ValueError):
        m.predict(X[:, :3])
