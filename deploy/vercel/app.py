from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import requests
from flask import Flask, render_template, request
from sqlalchemy import DateTime, Float, Integer, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class Base(DeclarativeBase):
    pass


class PredictionRecord(Base):
    __tablename__ = "prediction_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), index=True
    )
    original_filename: Mapped[str] = mapped_column(String(255))
    image_sha256: Mapped[str] = mapped_column(String(64), index=True)
    verdict: Mapped[str] = mapped_column(String(32), index=True)
    confidence: Mapped[float] = mapped_column(Float)
    ai_probability: Mapped[float] = mapped_column(Float)
    threshold: Mapped[float] = mapped_column(Float)
    model_version: Mapped[str] = mapped_column(String(128))
    inference_source: Mapped[str] = mapped_column(String(16))


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    ai_probability: float
    threshold: float


def _database_url() -> str:
    value = os.getenv("DATABASE_URL", "sqlite:////tmp/visionguard-history.sqlite3")
    if value.startswith("postgres://"):
        return value.replace("postgres://", "postgresql+psycopg://", 1)
    if value.startswith("postgresql://"):
        return value.replace("postgresql://", "postgresql+psycopg://", 1)
    return value


def create_app() -> Flask:
    app = Flask(__name__)
    max_upload_mb = int(os.getenv("MAX_UPLOAD_MB", "8"))
    app.config.update(
        SECRET_KEY=os.getenv("SECRET_KEY", "change-me"),
        MAX_CONTENT_LENGTH=max_upload_mb * 1024 * 1024,
    )

    database_url = _database_url()
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    engine = create_engine(database_url, pool_pre_ping=True, connect_args=connect_args)
    Base.metadata.create_all(engine)
    sessions = sessionmaker(engine, expire_on_commit=False)

    api_url = os.environ["INFERENCE_API_URL"].rstrip("/")
    api_key = os.environ["INFERENCE_API_KEY"]
    model_version = os.getenv("MODEL_VERSION", "visionguard-classifier@champion")

    @app.get("/")
    def index():
        return render_template("index.html", max_upload_mb=max_upload_mb)

    @app.post("/predict")
    def predict():
        uploaded = request.files.get("image")
        if uploaded is None or not uploaded.filename:
            return render_template("error.html", message="Choose an image before submitting."), 400
        safe_name = secure_filename(uploaded.filename)
        if Path(safe_name).suffix.lower() not in ALLOWED_EXTENSIONS:
            return render_template("error.html", message="Use a JPG, PNG, WEBP, or BMP image."), 400
        payload = uploaded.read()
        if not payload:
            return render_template("error.html", message="The uploaded file is empty."), 400

        try:
            response = requests.post(
                f"{api_url}/predict",
                files={"image": (safe_name, payload, "application/octet-stream")},
                headers={"X-API-Key": api_key},
                timeout=120,
            )
            response.raise_for_status()
            result_data = response.json()
        except requests.RequestException:
            app.logger.exception("Render inference request failed")
            return render_template(
                "error.html", message="The inference service is temporarily unavailable."
            ), 503

        result = Prediction(
            label=result_data["label"],
            confidence=float(result_data["confidence"]),
            ai_probability=float(result_data["ai_probability"]),
            threshold=float(result_data["threshold"]),
        )
        with sessions() as session:
            session.add(
                PredictionRecord(
                    original_filename=safe_name,
                    image_sha256=hashlib.sha256(payload).hexdigest(),
                    verdict=result.label,
                    confidence=result.confidence,
                    ai_probability=result.ai_probability,
                    threshold=result.threshold,
                    model_version=model_version,
                    inference_source="render-api",
                )
            )
            session.commit()
        return render_template(
            "result.html", result=result, filename=safe_name, model_version=model_version
        )

    @app.get("/history")
    def history():
        with sessions() as session:
            records = list(
                session.scalars(
                    select(PredictionRecord)
                    .order_by(PredictionRecord.created_at.desc())
                    .limit(100)
                )
            )
        return render_template("history.html", records=records)

    @app.get("/health")
    def health():
        database_ok = True
        try:
            with sessions() as session:
                session.execute(select(1))
        except Exception:
            database_ok = False
        return {
            "status": "healthy" if database_ok else "unhealthy",
            "database": "available" if database_ok else "unavailable",
            "inference_mode": "render-api",
            "model_version": model_version,
        }, 200 if database_ok else 503

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return render_template(
            "error.html", message=f"The image exceeds the {max_upload_mb} MB limit."
        ), 413

    return app


app = create_app()
