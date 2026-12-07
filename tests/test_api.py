import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.predict import MODEL_NAMES


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # runs the lifespan (loads models once)
        yield c


def student_features(client, row, stage):
    r = client.get(f"/students/{row}", params={"stage": stage})
    assert r.status_code == 200
    return r.json()["features"]


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["models_loaded"] >= 12


@pytest.mark.parametrize("stage", [1, 2, 3])
def test_schema(client, stage):
    body = client.get(f"/schema/{stage}").json()
    feats = {f["name"]: f for f in body["features"]}
    assert "Daytime/evening attendance" in feats  # trailing tab stripped
    course = feats["Course"]
    assert course["type"] == "categorical"
    assert {"value": 9254, "label": "Tourism"} in course["options"]
    assert feats["Debtor"]["type"] == "binary"
    assert feats["Age at enrollment"]["type"] == "numeric"
    assert ("Curricular units 1st sem (approved)" in feats) == (stage >= 2)


def test_schema_bad_stage(client):
    assert client.get("/schema/4").status_code == 422


@pytest.mark.parametrize("stage", [1, 2, 3])
@pytest.mark.parametrize("model", MODEL_NAMES)
def test_predict_every_stage_and_model(client, stage, model):
    feats = student_features(client, 0, stage)
    r = client.post("/predict", json={"stage": stage, "model": model, "features": feats})
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 <= body["p_dropout"] <= 1
    assert body["label"] in ("Dropout", "Graduate")
    assert len(body["contributions"]) == len(feats)
    vals = [abs(c["value"]) for c in body["contributions"]]
    assert vals == sorted(vals, reverse=True)
    assert set(body["others"]) == set(MODEL_NAMES) - {model}


def test_predict_matches_student_endpoint(client):
    s = client.get("/students/0", params={"stage": 3}).json()
    r = client.post("/predict", json={"stage": 3, "model": "xgboost", "features": s["features"]}).json()
    assert r["p_dropout"] == pytest.approx(s["p_by_model"]["xgboost"])


def test_predict_validation_errors(client):
    feats = student_features(client, 0, 3)

    missing = {k: v for k, v in feats.items() if k != "Course"}
    r = client.post("/predict", json={"stage": 3, "model": "rf", "features": missing})
    assert r.status_code == 422 and "missing" in r.text

    r = client.post("/predict", json={"stage": 3, "model": "rf", "features": {**feats, "Shoe size": 9}})
    assert r.status_code == 422 and "unknown" in r.text

    r = client.post("/predict", json={"stage": 3, "model": "rf", "features": {**feats, "Course": 1234}})
    assert r.status_code == 422 and "known code" in r.text

    r = client.post("/predict", json={"stage": 3, "model": "rf", "features": {**feats, "Age at enrollment": 500}})
    assert r.status_code == 422 and "range" in r.text

    r = client.post("/predict", json={"stage": 3, "model": "rf", "features": {**feats, "Age at enrollment": 20.5}})
    assert r.status_code == 422 and "whole number" in r.text

    r = client.post("/predict", json={"stage": 3, "model": "gpt", "features": feats})
    assert r.status_code == 422

    # stage-3 features are not valid for stage 1
    r = client.post("/predict", json={"stage": 1, "model": "rf", "features": feats})
    assert r.status_code == 422 and "unknown" in r.text


def test_whatif(client):
    # pick the highest-risk test student so there is something to improve
    top = client.get("/students", params={"stage": 3, "model": "adaboost", "limit": 1}).json()["items"][0]
    feats = student_features(client, top["row"], 3)
    r = client.post("/whatif", json={"stage": 3, "model": "adaboost", "features": feats})
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["changes"]) <= 3
    for c in body["changes"]:
        assert set(c) == {"change", "p_before", "p_after", "flips"}
        assert c["p_after"] < c["p_before"] == pytest.approx(body["p_before"])
    p_after = [c["p_after"] for c in body["changes"]]
    assert p_after == sorted(p_after)


def test_students_filters(client):
    all_ = client.get("/students", params={"stage": 2, "model": "rf", "limit": 1000}).json()
    mis = client.get("/students", params={"stage": 2, "model": "rf", "filter": "misclassified", "limit": 1000}).json()
    dis = client.get("/students", params={"stage": 2, "filter": "disagree", "limit": 1000}).json()
    assert all_["total"] == 726
    assert 0 < mis["total"] < all_["total"]
    assert all(not s["correct"] for s in mis["items"])
    assert 0 < dis["total"] < all_["total"]
    risks = [s["p_dropout"] for s in all_["items"]]
    assert risks == sorted(risks, reverse=True)


def test_students_paging_and_404(client):
    page = client.get("/students", params={"stage": 1, "limit": 5, "offset": 5}).json()
    assert len(page["items"]) == 5
    assert client.get("/students/999999", params={"stage": 1}).status_code == 404


def test_metrics(client):
    body = client.get("/metrics").json()
    for stage in ("1", "2", "3"):
        for model in MODEL_NAMES:
            m = body["stages"][stage][model]
            assert {"f1_dropout", "precision", "recall", "accuracy", "roc_auc", "confusion_matrix"} <= set(m)


def test_cors(client):
    r = client.options("/predict", headers={"Origin": "http://localhost:5173",
                                            "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"
    r = client.get("/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in r.headers


def test_default_model_is_xgboost(client):
    feats = student_features(client, 0, 3)
    assert client.post("/predict", json={"stage": 3, "features": feats}).json()["model"] == "xgboost"
    assert client.get("/students", params={"stage": 3, "limit": 1}).json()["model"] == "xgboost"
