from datetime import datetime
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    Float,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.database import Base


class Prediction(Base):
    __tablename__ = "predictions"
    __table_args__ = (
        CheckConstraint("source IN ('train', 'inference')", name="ck_predictions_source"),
        {"schema": "public"},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    stage: Mapped[str] = mapped_column(String(32), nullable=False)
    source: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    source_id: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    source_timestamp: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    actual_label: Mapped[int | None] = mapped_column(Integer)
    predicted_label: Mapped[int] = mapped_column(Integer, nullable=False)
    predicted_category: Mapped[str | None] = mapped_column(Text)
    predicted_probability: Mapped[float | None] = mapped_column(Float)

    inference_input: Mapped["InferenceInput | None"] = relationship(
        back_populates="prediction", uselist=False
    )


class InferenceInput(Base):
    __tablename__ = "inference_inputs"
    __table_args__ = ({"schema": "public"},)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    prediction_id: Mapped[int] = mapped_column(
        ForeignKey("public.predictions.id", ondelete="CASCADE"), nullable=False, unique=True
    )
    source_id: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    parameters: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)

    prediction: Mapped[Prediction] = relationship(back_populates="inference_input")