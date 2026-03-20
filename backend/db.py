from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import DateTime, Integer, String, Text, create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )

    predicted_class: Mapped[int] = mapped_column(Integer, nullable=False)
    predicted_label: Mapped[str] = mapped_column(String(64), nullable=False)

    input_json: Mapped[str] = mapped_column(Text, nullable=False)
    probabilities_json: Mapped[str] = mapped_column(Text, nullable=False)


def build_engine(database_url: str):
    # SQLite için threading kısıtı (aynı process içinde istekler) engellenir.
    connect_args = {}
    if database_url.startswith("sqlite"):
        connect_args = {"check_same_thread": False}
    return create_engine(database_url, connect_args=connect_args)


def get_session_factory(database_url: str):
    engine = build_engine(database_url)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False)


def get_engine_and_session_factory(database_url: str) -> tuple[Engine, sessionmaker]:
    engine = build_engine(database_url)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    return engine, session_factory


def init_db(engine) -> None:
    Base.metadata.create_all(bind=engine)


def prediction_to_json(input_data: Any, probabilities: list[float]) -> tuple[str, str]:
    return json.dumps(input_data, ensure_ascii=False), json.dumps(probabilities, ensure_ascii=False)

