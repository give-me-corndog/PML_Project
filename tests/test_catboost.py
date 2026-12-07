import pickle

import numpy as np
import pytest
from sklearn.base import clone

from src.catboost import MyCatBoostClassifier, ordered_target_stat


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    n = 400
    X = rng.uniform(0, 1, (n, 4))
    cat = rng.integers(0, 6, n)                       # categorical code column (TS-encoded)
    score = 2 * X[:, 0] - X[:, 1] + (cat >= 4) * 0.8
    y = np.where(score > 0.6, "Dropout", "Graduate")
    return np.column_stack([X, cat]).astype(float), y


def test_ordered_target_stat_matches_brute_force():
    rng = np.random.default_rng(1)
    for _ in range(20):
        n = int(rng.integers(1, 50))
        codes, y, perm = rng.integers(0, 4, n), rng.integers(0, 2, n).astype(float), rng.permutation(n)
        fast = ordered_target_stat(codes, y, perm, prior=0.3, a=1.0)
        for pos, i in enumerate(perm):
            prev = perm[:pos]
            same = prev[codes[prev] == codes[i]]
            assert fast[i] == pytest.approx((y[same].sum() + 0.3) / (len(same) + 1.0))


def test_ordered_target_stat_ignores_own_label():
    # each row is the first of its category, so it only sees the prior, never its own label
    ts = ordered_target_stat(np.arange(5), np.ones(5), np.arange(5), prior=0.2, a=1.0)
    np.testing.assert_allclose(ts, 0.2)


def test_fits_toy_data(toy):
    X, y = toy
    m = MyCatBoostClassifier(n_estimators=100, learning_rate=0.1, depth=4,
                             categorical_features=[4], random_state=0).fit(X, y)
    assert (m.predict(X) == y).mean() > 0.9
    assert m.ts_features_ == [4]
    assert len(m.trees_) == 100
    # oblivious trees: one (feature, threshold) per level and 2^levels leaf values
    feats, thrs, values = m.trees_[0]
    assert len(feats) == len(thrs) <= 4 and len(values) == 2 ** len(feats)
    np.testing.assert_allclose(m.feature_importances_.sum(), 1.0)
    assert m.feature_importances_[0] > m.feature_importances_[3]


def test_low_cardinality_categorical_is_not_ts_encoded(toy):
    X, y = toy
    X = X.copy()
    X[:, 4] = X[:, 4] % 2                             # binary code: split on directly
    m = MyCatBoostClassifier(n_estimators=10, categorical_features=[4]).fit(X, y)
    assert m.ts_features_ == []


def test_proba_shapes_and_threshold(toy):
    X, y = toy
    m = MyCatBoostClassifier(n_estimators=50, categorical_features=[4], random_state=0).fit(X, y)
    P = m.predict_proba(X[:10])
    assert P.shape == (10, 2)
    np.testing.assert_allclose(P.sum(axis=1), 1.0)
    assert np.all((P >= 0) & (P <= 1))
    np.testing.assert_array_equal(m.predict(X[:10]), m.classes_[(P[:, 1] > 0.5).astype(int)])


def test_balanced_class_weights_raise_minority_recall():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(600, 3))
    y = np.where(X[:, 0] + rng.normal(scale=1.0, size=600) > 1.3, "Dropout", "Graduate")  # ~15% Dropout
    kw = dict(n_estimators=60, depth=3, random_state=0)
    plain = MyCatBoostClassifier(**kw).fit(X, y)
    bal = MyCatBoostClassifier(**kw, auto_class_weights="Balanced").fit(X, y)
    pos = y == "Dropout"
    assert (bal.predict(X)[pos] == "Dropout").mean() > (plain.predict(X)[pos] == "Dropout").mean()


def test_seeded_fit_is_deterministic(toy):
    X, y = toy
    kw = dict(n_estimators=30, categorical_features=[4], random_state=7)
    a = MyCatBoostClassifier(**kw).fit(X, y).predict_proba(X)
    b = MyCatBoostClassifier(**kw).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(a, b)


def test_unseen_category_and_out_of_range_inputs(toy):
    X, y = toy
    m = MyCatBoostClassifier(n_estimators=20, categorical_features=[4]).fit(X, y)
    weird = np.array([[5.0, -3.0, 0.5, 0.5, 99.0]])  # 99 is an unseen category -> prior
    assert m.predict(weird).shape == (1,)
    assert np.isfinite(m.decision_function(weird)).all()


def test_clone_and_pickle_roundtrip(toy):
    X, y = toy
    m = MyCatBoostClassifier(n_estimators=30, learning_rate=0.1, categorical_features=[4])
    assert clone(m).get_params() == m.get_params()
    m.fit(X, y)
    m2 = pickle.loads(pickle.dumps(m))
    np.testing.assert_allclose(m2.predict_proba(X), m.predict_proba(X))


def test_bad_inputs_raise(toy):
    X, y = toy
    m = MyCatBoostClassifier(n_estimators=5).fit(X, y)
    with pytest.raises(ValueError):
        m.predict(X[:, :3])
    with pytest.raises(ValueError):
        MyCatBoostClassifier(auto_class_weights="SqrtBalanced").fit(X, y)
    with pytest.raises(ValueError):
        MyCatBoostClassifier().fit(X, np.array(["a", "b", "c", "d"] * 100))
