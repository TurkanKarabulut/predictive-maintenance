import pytest
from fastapi.testclient import TestClient

from api import app, health_status


NORMAL = {
    "type": "M",
    "air_temperature": 298.1,
    "process_temperature": 308.6,
    "rotational_speed": 1551,
    "torque": 42.8,
    "tool_wear": 0,
}
FAULT = {**NORMAL, "rotational_speed": 1350, "torque": 65, "tool_wear": 200}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "PM_DATABASE_URL", f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    )
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize("probability, expected", [
    (0.10, "Normal"),
    (0.30, "Warning"),
    (0.45, "Warning"),
    (0.453, "Fault"),
    (0.99, "Fault"),
])
def test_health_status_bands(probability, expected):
    assert health_status(probability, 0.3, 0.453) == expected


def test_prediction_is_saved_with_inputs_and_explanation(client):
    created = client.post("/predict", json=NORMAL).json()

    saved = client.get(f"/predictions/{created['prediction_id']}")
    assert saved.status_code == 200
    saved = saved.json()
    assert saved["inputs"] == {**NORMAL, "rotational_speed": 1551.0,
                               "tool_wear": 0.0}
    assert saved["probability"] == pytest.approx(created["probability"])
    assert saved["status"] == created["status"]
    assert saved["model_version"] == created["model_version"]
    assert saved["explanation"] == created["explanation"]


def test_history_is_newest_first_and_filterable(client):
    first = client.post("/predict", json=NORMAL).json()
    second = client.post("/predict", json=FAULT).json()

    history = client.get("/predictions").json()
    assert [p["id"] for p in history] == [
        second["prediction_id"], first["prediction_id"]]

    faults = client.get("/predictions", params={"status": "Fault"}).json()
    assert [p["id"] for p in faults] == [second["prediction_id"]]


def test_fault_creates_alert_that_can_be_acknowledged(client):
    normal = client.post("/predict", json=NORMAL).json()
    fault = client.post("/predict", json=FAULT).json()
    assert normal["status"] == "Normal"
    assert fault["status"] == "Fault"

    alerts = client.get("/alerts").json()
    assert len(alerts) == 1
    alert = alerts[0]
    assert alert["prediction_id"] == fault["prediction_id"]
    assert alert["level"] == "Fault"

    acknowledged = client.post(f"/alerts/{alert['id']}/acknowledge").json()
    assert acknowledged["acknowledged"] is True
    assert client.get("/alerts").json() == []
    assert len(client.get("/alerts", params={"active": False}).json()) == 1


def test_stats_summarize_saved_predictions(client):
    client.post("/predict", json=NORMAL)
    client.post("/predict", json=NORMAL)
    fault = client.post("/predict", json=FAULT).json()

    stats = client.get("/stats").json()
    assert stats["total_predictions"] == 3
    assert stats["by_status"]["Normal"] == 2
    assert stats["by_status"]["Fault"] == 1
    assert stats["active_alerts"] == 1
    assert stats["last_prediction"]["id"] == fault["prediction_id"]
    assert stats["model"]["version"] == fault["model_version"]


def test_unknown_ids_return_404(client):
    assert client.get("/predictions/999").status_code == 404
    assert client.post("/alerts/999/acknowledge").status_code == 404


def test_model_is_registered_once_across_restarts(client, tmp_path):
    import database as db
    from sqlalchemy import func, select

    with TestClient(app):
        pass
    sessions = db.make_session_factory(
        f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    with sessions() as session:
        assert session.scalar(
            select(func.count()).select_from(db.ModelRecord)) == 1
