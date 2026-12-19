"""Prediction database (SQLAlchemy). SQLite file data/fairckd.db by default; PostgreSQL with e.g.
    set DATABASE_URL=postgresql+psycopg://user:password@localhost:5432/fairckd
Open the SQLite file in DBeaver (New connection -> SQLite -> data/fairckd.db) and look at table `predictions`."""
from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, String, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_URL = f"sqlite:///{(ROOT / 'data' / 'fairckd.db').as_posix()}"


class Base(DeclarativeBase):
    pass


class Prediction(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    patient_id: Mapped[str | None] = mapped_column(String(64))
    dataset: Mapped[str] = mapped_column(String(32))
    feature_set: Mapped[str] = mapped_column(String(120))
    attribute: Mapped[str] = mapped_column(String(40))
    patient_group: Mapped[str | None] = mapped_column(String(60))
    model_kind: Mapped[str] = mapped_column(String(20))
    model_name: Mapped[str] = mapped_column(String(80))
    probability: Mapped[float] = mapped_column(Float)
    threshold: Mapped[float] = mapped_column(Float)
    ckd: Mapped[bool] = mapped_column(Boolean)
    latency_ms: Mapped[float] = mapped_column(Float)
    inputs: Mapped[dict] = mapped_column(JSON)
    top_factors: Mapped[list | None] = mapped_column(JSON)


VIEW_SQL = """CREATE VIEW IF NOT EXISTS v_predictions AS
SELECT id, created_at, patient_id, dataset, attribute, patient_group, model_kind, model_name,
       ROUND(probability * 100, 1) AS risk_percent, ROUND(threshold * 100, 1) AS threshold_percent,
       CASE WHEN ckd THEN 'CKD likely' ELSE 'CKD unlikely' END AS decision, latency_ms
FROM predictions"""


def make_engine(url: str | None = None):
    url = url or os.environ.get("DATABASE_URL", DEFAULT_URL)
    eng = create_engine(url, future=True)
    Base.metadata.create_all(eng)
    sql = VIEW_SQL
    if eng.dialect.name == "postgresql":
        sql = VIEW_SQL.replace("CREATE VIEW IF NOT EXISTS", "CREATE OR REPLACE VIEW")
    with eng.begin() as c:
        c.execute(text(sql))
    return eng


def session_factory(engine):
    return sessionmaker(engine, expire_on_commit=False, class_=Session)
