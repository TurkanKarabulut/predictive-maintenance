"""Kalıcı kayıt: modeller, tahminler, tahmin girdileri ve alarmlar.

Varsayılan veri tabanı proje içindeki data/app.db SQLite dosyasıdır.
PM_DATABASE_URL ortam değişkeniyle başka bir veri tabanı (örneğin
testlerde geçici bir SQLite dosyası ya da PostgreSQL) kullanılabilir;
SQLAlchemy sayesinde kod değişmez.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    func,
    select,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    sessionmaker,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URL = f"sqlite:///{(ROOT / 'data' / 'app.db').as_posix()}"


def utc_now():
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class ModelRecord(Base):
    __tablename__ = "models"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    version: Mapped[str] = mapped_column(String(50), unique=True)
    artifact: Mapped[str] = mapped_column(String(200))
    trained_at: Mapped[str] = mapped_column(String(50))
    decision_threshold: Mapped[float] = mapped_column(Float)
    warning_threshold: Mapped[float] = mapped_column(Float)
    test_metrics_json: Mapped[str] = mapped_column(Text)
    registered_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now)


class PredictionRecord(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, index=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("models.id"))
    probability: Mapped[float] = mapped_column(Float)
    prediction: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(10), index=True)
    explanation_json: Mapped[str] = mapped_column(Text)

    model: Mapped[ModelRecord] = relationship()
    features: Mapped["PredictionFeatures"] = relationship(
        back_populates="prediction", uselist=False,
        cascade="all, delete-orphan")
    alert: Mapped["AlertRecord | None"] = relationship(
        back_populates="prediction", uselist=False,
        cascade="all, delete-orphan")


class PredictionFeatures(Base):
    __tablename__ = "prediction_features"

    id: Mapped[int] = mapped_column(primary_key=True)
    prediction_id: Mapped[int] = mapped_column(
        ForeignKey("predictions.id"), unique=True)
    type: Mapped[str] = mapped_column(String(1))
    air_temperature: Mapped[float] = mapped_column(Float)
    process_temperature: Mapped[float] = mapped_column(Float)
    rotational_speed: Mapped[float] = mapped_column(Float)
    torque: Mapped[float] = mapped_column(Float)
    tool_wear: Mapped[float] = mapped_column(Float)

    prediction: Mapped[PredictionRecord] = relationship(
        back_populates="features")


class AlertRecord(Base):
    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(primary_key=True)
    prediction_id: Mapped[int] = mapped_column(
        ForeignKey("predictions.id"), unique=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now)
    level: Mapped[str] = mapped_column(String(10))
    message: Mapped[str] = mapped_column(Text)
    acknowledged: Mapped[bool] = mapped_column(
        Boolean, default=False, index=True)
    acknowledged_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True)

    prediction: Mapped[PredictionRecord] = relationship(
        back_populates="alert")


def make_session_factory(url: str | None = None):
    url = url or os.environ.get("PM_DATABASE_URL", DEFAULT_URL)
    if url.startswith("sqlite:///"):
        Path(url.removeprefix("sqlite:///")).parent.mkdir(
            parents=True, exist_ok=True)
    engine = create_engine(url)
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)


def register_model(session: Session, metadata: dict) -> ModelRecord:
    """Modeli sürümüne göre bir kez kaydeder; varsa mevcut kaydı döndürür."""
    record = session.scalar(
        select(ModelRecord).where(
            ModelRecord.version == metadata["model_version"]))
    if record is None:
        record = ModelRecord(
            name=metadata["model_name"],
            version=metadata["model_version"],
            artifact=metadata["artifact"],
            trained_at=metadata["created_at_utc"],
            decision_threshold=metadata["decision_threshold"],
            warning_threshold=metadata["warning_threshold"],
            test_metrics_json=json.dumps(metadata.get("test_metrics", {})),
        )
        session.add(record)
        session.commit()
    return record


ALERT_MESSAGES = {
    "Warning": "Arıza olasılığı uyarı eşiğini aştı; makine izlemeye alınmalı.",
    "Fault": "Arıza olasılığı karar eşiğini aştı; bakım kontrolü önerilir.",
}


def save_prediction(session: Session, model: ModelRecord, inputs: dict,
                    probability: float, prediction: int, status: str,
                    explanation: dict) -> PredictionRecord:
    record = PredictionRecord(
        model_id=model.id,
        probability=probability,
        prediction=prediction,
        status=status,
        explanation_json=json.dumps(explanation, ensure_ascii=False),
        features=PredictionFeatures(**inputs),
    )
    if status in ALERT_MESSAGES:
        record.alert = AlertRecord(
            level=status, message=ALERT_MESSAGES[status])
    session.add(record)
    session.commit()
    return record


def count_by_status(session: Session) -> dict:
    rows = session.execute(
        select(PredictionRecord.status, func.count())
        .group_by(PredictionRecord.status)).all()
    counts = {"Normal": 0, "Warning": 0, "Fault": 0}
    counts.update({status: n for status, n in rows})
    return counts
