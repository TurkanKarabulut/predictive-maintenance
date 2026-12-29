import pytest
from fastapi.testclient import TestClient

from api import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "PM_DATABASE_URL", f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    )
    with TestClient(app) as test_client:
        yield test_client


def test_home_page_has_all_four_screens(client):
    html = client.get("/").text
    for page in ["dashboard", "tahmin", "gecmis", "modeller"]:
        assert f'id="page-{page}"' in html
        assert f'href="#{page}"' in html


@pytest.mark.parametrize("kind, expected", [("failure", 1), ("normal", 0)])
def test_sample_returns_test_record_of_requested_kind(client, kind, expected):
    sample = client.get("/sample", params={"kind": kind}).json()
    assert sample["actual_failure"] == expected
    assert set(sample["inputs"]) == {
        "type", "air_temperature", "process_temperature",
        "rotational_speed", "torque", "tool_wear"}

    # Getirilen kayıt doğrudan tahmine gönderilebilmelidir.
    assert client.post("/predict", json=sample["inputs"]).status_code == 200


def test_sample_comes_from_test_split(client):
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    split = json.loads(
        (root / "reports" / "split_indices.json").read_text("utf-8"))
    test_udis = {i + 1 for i in split["test"]}  # UDI = satır indeksi + 1
    for _ in range(20):
        assert client.get("/sample").json()["udi"] in test_udis


def test_invalid_sample_kind_is_rejected(client):
    assert client.get("/sample", params={"kind": "x"}).status_code == 422


def test_model_comparison_matches_report_files(client):
    data = client.get("/model-comparison").json()
    assert data["test"]["final"]["f1"] == pytest.approx(0.88)
    assert data["test"]["interim"]["f1"] == pytest.approx(0.6211, abs=1e-4)
    assert {r["method"] for r in data["rule_baseline"]} >= {
        "kural tabanlı", "final RF"}
    assert len(data["ablation"]) == 8


def test_figures_are_served(client):
    for name in ["shap_global_importance.png", "precision_recall_curve.png"]:
        response = client.get(f"/figures/{name}")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"
