from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Literal

Status = Literal["Normal", "Warning", "Fault"]
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select

import numpy as np

import database as db
from explain import Explainer


ROOT = Path(__file__).resolve().parents[1]


class PredictionInput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "example": {
                "type": "M",
                "air_temperature": 298.1,
                "process_temperature": 308.6,
                "rotational_speed": 1551,
                "torque": 42.8,
                "tool_wear": 0,
            }
        },
    )

    type: Literal["L", "M", "H"]
    air_temperature: float = Field(gt=0, description="Kelvin")
    process_temperature: float = Field(gt=0, description="Kelvin")
    rotational_speed: float = Field(gt=0, description="rpm")
    torque: float = Field(ge=0, description="Nm")
    tool_wear: float = Field(ge=0, description="Dakika")


class Contribution(BaseModel):
    feature: str
    label: str
    value: float | str
    contribution: float


class Explanation(BaseModel):
    method: str
    base_value: float
    contributions: list[Contribution]


class PredictionOutput(BaseModel):
    prediction_id: int
    prediction: int
    status: Status
    probability: float
    decision_threshold: float
    warning_threshold: float
    model_name: str
    model_version: str
    timestamp_utc: str
    explanation: Explanation


class PredictionSummary(BaseModel):
    id: int
    timestamp_utc: str
    status: Status
    prediction: int
    probability: float
    model_version: str
    inputs: dict
    alert_id: int | None


class PredictionDetail(PredictionSummary):
    explanation: Explanation


class AlertOutput(BaseModel):
    id: int
    prediction_id: int
    timestamp_utc: str
    level: Literal["Warning", "Fault"]
    message: str
    probability: float
    acknowledged: bool
    acknowledged_at: str | None


def health_status(probability, warning_threshold, decision_threshold):
    """Normal / Warning / Fault.

    Fault: olasılık >= karar eşiği (CV'de F1'i en yükselten eşik).
    Warning: uyarı eşiği <= olasılık < karar eşiği. Uyarı eşiği,
    kaçırılan arızaları azaltmak için out-of-fold analizinden seçilmiştir.
    """
    if probability >= decision_threshold:
        return "Fault"
    if probability >= warning_threshold:
        return "Warning"
    return "Normal"


def _iso(value):
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.isoformat()


def _summary(record):
    f = record.features
    return {
        "id": record.id,
        "timestamp_utc": _iso(record.created_at),
        "status": record.status,
        "prediction": record.prediction,
        "probability": record.probability,
        "model_version": record.model.version,
        "inputs": {
            "type": f.type,
            "air_temperature": f.air_temperature,
            "process_temperature": f.process_temperature,
            "rotational_speed": f.rotational_speed,
            "torque": f.torque,
            "tool_wear": f.tool_wear,
        },
        "alert_id": record.alert.id if record.alert else None,
    }


def _alert(alert):
    return {
        "id": alert.id,
        "prediction_id": alert.prediction_id,
        "timestamp_utc": _iso(alert.created_at),
        "level": alert.level,
        "message": alert.message,
        "probability": alert.prediction.probability,
        "acknowledged": alert.acknowledged,
        "acknowledged_at": _iso(alert.acknowledged_at),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    metadata_path = ROOT / "models" / "metadata.json"
    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )
    model_path = ROOT / "models" / metadata["artifact"]

    app.state.model = joblib.load(model_path)
    app.state.metadata = metadata
    app.state.explainer = Explainer(app.state.model)
    # Arayüzdeki "veri setinden kayıt getir" için yalnızca test kümesi
    # kayıtları kullanılır (model bu kayıtları eğitimde görmemiştir).
    split = json.loads(
        (ROOT / "reports" / "split_indices.json").read_text(encoding="utf-8"))
    data = pd.read_csv(ROOT / "data" / "raw" / "ai4i2020.csv")
    app.state.samples = data.loc[split["test"]].reset_index(drop=True)
    app.state.rng = np.random.default_rng()
    app.state.sessions = db.make_session_factory()
    with app.state.sessions() as session:
        app.state.model_id = db.register_model(session, metadata).id

    yield


app = FastAPI(
    title="Predictive Maintenance API",
    description="AI4I verisiyle egitilmis ariza tespit prototipi.",
    version="0.2.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": True,
        "model_version": app.state.metadata["model_version"],
    }


@app.post("/predict", response_model=PredictionOutput)
def predict(payload: PredictionInput):
    row = {
        "Type": payload.type,
        "Air temperature [K]": payload.air_temperature,
        "Process temperature [K]": payload.process_temperature,
        "Rotational speed [rpm]": payload.rotational_speed,
        "Torque [Nm]": payload.torque,
        "Tool wear [min]": payload.tool_wear,
    }

    metadata = app.state.metadata
    frame = pd.DataFrame(
        [row],
        columns=metadata["features"],
    )

    probability = float(
        app.state.model.predict_proba(frame)[0, 1]
    )
    threshold = float(metadata["decision_threshold"])
    warning_threshold = float(metadata["warning_threshold"])
    prediction = int(probability >= threshold)
    status = health_status(probability, warning_threshold, threshold)
    explanation = app.state.explainer.explain_one(frame)

    with app.state.sessions() as session:
        model = session.get(db.ModelRecord, app.state.model_id)
        record = db.save_prediction(
            session, model, payload.model_dump(), probability,
            prediction, status, explanation,
        )
        prediction_id = record.id
        created_at = _iso(record.created_at)

    return PredictionOutput(
        prediction_id=prediction_id,
        prediction=prediction,
        status=status,
        probability=probability,
        decision_threshold=threshold,
        warning_threshold=warning_threshold,
        model_name=metadata["model_name"],
        model_version=metadata["model_version"],
        timestamp_utc=created_at,
        explanation=explanation,
    )


@app.get("/predictions", response_model=list[PredictionSummary])
def list_predictions(
    status: Status | None = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    """Geçmiş tahminler, en yeniden eskiye; isteğe bağlı durum filtresi."""
    query = select(db.PredictionRecord).order_by(
        db.PredictionRecord.id.desc())
    if status:
        query = query.where(db.PredictionRecord.status == status)
    with app.state.sessions() as session:
        records = session.scalars(query.limit(limit).offset(offset)).all()
        return [_summary(r) for r in records]


@app.get("/predictions/{prediction_id}", response_model=PredictionDetail)
def get_prediction(prediction_id: int):
    with app.state.sessions() as session:
        record = session.get(db.PredictionRecord, prediction_id)
        if record is None:
            raise HTTPException(404, "Tahmin bulunamadı.")
        return {**_summary(record),
                "explanation": json.loads(record.explanation_json)}


@app.get("/alerts", response_model=list[AlertOutput])
def list_alerts(active: bool = True,
                limit: int = Query(50, ge=1, le=500)):
    """Alarmlar; varsayılan olarak yalnızca onaylanmamış (aktif) olanlar."""
    query = select(db.AlertRecord).order_by(db.AlertRecord.id.desc())
    if active:
        query = query.where(db.AlertRecord.acknowledged.is_(False))
    with app.state.sessions() as session:
        return [_alert(a) for a in session.scalars(query.limit(limit))]


@app.post("/alerts/{alert_id}/acknowledge", response_model=AlertOutput)
def acknowledge_alert(alert_id: int):
    with app.state.sessions() as session:
        alert = session.get(db.AlertRecord, alert_id)
        if alert is None:
            raise HTTPException(404, "Alarm bulunamadı.")
        if not alert.acknowledged:
            alert.acknowledged = True
            alert.acknowledged_at = db.utc_now()
            session.commit()
        return _alert(alert)


@app.get("/stats")
def stats():
    """Dashboard özeti."""
    metadata = app.state.metadata
    with app.state.sessions() as session:
        counts = db.count_by_status(session)
        active_alerts = session.scalar(
            select(func.count()).select_from(db.AlertRecord)
            .where(db.AlertRecord.acknowledged.is_(False)))
        last = session.scalar(select(db.PredictionRecord)
                              .order_by(db.PredictionRecord.id.desc()))
        return {
            "total_predictions": sum(counts.values()),
            "by_status": counts,
            "active_alerts": active_alerts,
            "last_prediction": _summary(last) if last else None,
            "model": {
                "name": metadata["model_name"],
                "version": metadata["model_version"],
                "decision_threshold": metadata["decision_threshold"],
                "warning_threshold": metadata["warning_threshold"],
                "test_metrics": metadata.get("test_metrics", {}),
            },
        }


SAMPLE_COLUMNS = {
    "type": "Type",
    "air_temperature": "Air temperature [K]",
    "process_temperature": "Process temperature [K]",
    "rotational_speed": "Rotational speed [rpm]",
    "torque": "Torque [Nm]",
    "tool_wear": "Tool wear [min]",
}


@app.get("/sample")
def sample(kind: Literal["any", "failure", "normal"] = "any"):
    """Test kümesinden rastgele bir kayıt (veri oynatma)."""
    rows = app.state.samples
    if kind == "failure":
        rows = rows[rows["Machine failure"] == 1]
    elif kind == "normal":
        rows = rows[rows["Machine failure"] == 0]
    row = rows.iloc[int(app.state.rng.integers(len(rows)))]
    inputs = {
        key: (row[column] if key == "type" else float(row[column]))
        for key, column in SAMPLE_COLUMNS.items()
    }
    modes = [m for m in ["TWF", "HDF", "PWF", "OSF", "RNF"] if row[m] == 1]
    return {
        "udi": int(row["UDI"]),
        "inputs": inputs,
        "actual_failure": int(row["Machine failure"]),
        "failure_modes": modes,
    }


def _records(path):
    frame = pd.read_csv(path, encoding="utf-8-sig")
    return json.loads(frame.to_json(orient="records"))


@app.get("/model-comparison")
def model_comparison():
    """Deney sonuçları: rapordaki tabloların kaynağı olan dosyalardan."""
    reports = ROOT / "reports"
    experiments = reports / "experiments"
    statistics = json.loads(
        (experiments / "statistical_tests.json").read_text(encoding="utf-8"))
    return {
        "test": {
            "interim": statistics["test_set"]["interim"],
            "final": statistics["test_set"]["final"],
            "mcnemar_p": statistics["test_set"]["mcnemar_p"],
        },
        "validation_single_split": _records(reports / "validation_metrics.csv"),
        "cv_imbalance": _records(reports / "cv_imbalance_comparison.csv"),
        "cv_search": _records(reports / "cv_hyperparameter_search.csv"),
        "ablation": _records(experiments / "ablation.csv"),
        "rule_baseline": _records(experiments / "rule_baseline.csv"),
        "type_shift": _records(experiments / "type_shift.csv"),
        "significance": statistics["comparisons"],
    }


app.mount("/figures", StaticFiles(directory=ROOT / "reports" / "figures"),
          name="figures")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "web" / "index.html")
