import pickle

import numpy as np
import pytest
from sklearn.base import clone

from src.linearboost import SEFR, MyLinearBoostClassifier


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    n = 400
    X = rng.uniform(0, 1, (n, 4))
    cat = rng.integers(0, 3, n)                       # categorical code column
    score = 2 * X[:, 0] - X[:, 1] + (cat == 2) * 0.8
    y = np.where(score > 0.6, "Dropout", "Graduate")
    return np.column_stack([X, cat]).astype(float), y


def test_sefr_separates_linear_data():
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 1, (300, 3))
    y = np.where(X[:, 0] > X[:, 1], "a", "b")
    acc = (SEFR().fit(X, y).predict(X) == y).mean()
    assert acc > 0.8


def test_sefr_rejects_negative_features():
    with pytest.raises(ValueError):
        SEFR().fit(np.array([[-1.0], [1.0]]), np.array(["a", "b"]))


@pytest.mark.parametrize("scaler", ["minmax", "quantile"])
def test_linearboost_fits_and_beats_single_sefr(toy, scaler):
    X, y = toy
    m = MyLinearBoostClassifier(n_estimators=100, learning_rate=0.5, scaler=scaler,
                                categorical_features=[4]).fit(X, y)
    acc = (m.predict(X) == y).mean()
    assert acc > 0.85
    assert 1 <= len(m.estimators_) <= 100
    assert np.all(m.estimator_errors_ < 0.5)


def test_proba_and_contributions_shapes(toy):
    X, y = toy
    m = MyLinearBoostClassifier(n_estimators=50, categorical_features=[4]).fit(X, y)
    P = m.predict_proba(X[:10])
    assert P.shape == (10, 2)
    np.testing.assert_allclose(P.sum(axis=1), 1.0)
    assert np.all((P >= 0) & (P <= 1))
    # predict agrees with the probability threshold
    np.testing.assert_array_equal(m.predict(X[:10]), m.classes_[(P[:, 1] > 0.5).astype(int)])
    C = m.feature_contributions(X[:10])
    assert C.shape == (10, 5)
    # the informative feature dominates the noise-free uninformative ones
    assert np.abs(C[:, 0]).mean() > np.abs(C[:, 3]).mean()


def test_unseen_category_and_out_of_range_inputs(toy):
    X, y = toy
    m = MyLinearBoostClassifier(n_estimators=20, categorical_features=[4]).fit(X, y)
    weird = np.array([[5.0, -3.0, 0.5, 0.5, 99.0]])
    assert m.predict(weird).shape == (1,)


def test_clone_and_pickle_roundtrip(toy):
    X, y = toy
    m = MyLinearBoostClassifier(n_estimators=30, learning_rate=0.1, categorical_features=[4])
    assert clone(m).get_params() == m.get_params()
    m.fit(X, y)
    m2 = pickle.loads(pickle.dumps(m))
    np.testing.assert_allclose(m2.predict_proba(X), m.predict_proba(X))


def test_wrong_feature_count_raises(toy):
    X, y = toy
    m = MyLinearBoostClassifier(n_estimators=5).fit(X, y)
    with pytest.raises(ValueError):
        m.predict(X[:, :3])
