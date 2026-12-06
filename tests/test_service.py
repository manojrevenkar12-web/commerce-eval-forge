from fastapi.testclient import TestClient

from forge.service.app import app

client = TestClient(app)


def test_tasks_are_listed_without_errors():
    r = client.get("/v1/tasks")
    assert r.status_code == 200 and all(t["errors"] == [] for t in r.json())


def test_compare_reports_a_significant_gain():
    r = client.post("/v1/compare", json={"candidate": [1, 1, 1, 0] * 200, "production": [0, 1, 0, 0] * 200})
    assert r.status_code == 200 and r.json()["significant_gain"]


def test_compare_rejects_mismatched_inputs():
    assert client.post("/v1/compare", json={"candidate": [1], "production": [1, 0]}).status_code == 422


def test_judge_agreement():
    r = client.post("/v1/judge/agreement", json={"scores": [0.9, 0.1, 0.8, 0.2], "labels": [1, 0, 1, 0]})
    assert r.json()["auroc"] == 1.0
