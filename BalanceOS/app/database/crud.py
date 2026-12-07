from typing import Any

from sqlalchemy import insert
from sqlalchemy.orm import Session

from app.database.database import SessionLocal
from app.database.models import InferenceInput, Prediction


def insert_training_predictions(rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with SessionLocal.begin() as session:
        session.execute(insert(Prediction), rows)


def insert_inference_result(
    prediction_values: dict[str, Any], input_values: dict[str, Any]
) -> int:
    return insert_inference_results([(prediction_values, input_values)])[0]


def insert_inference_results(
    rows: list[tuple[dict[str, Any], dict[str, Any]]],
) -> list[int]:
    if not rows:
        return []
    ids = []
    with SessionLocal.begin() as session:  # type: Session
        for prediction_values, input_values in rows:
            prediction = Prediction(**prediction_values)
            session.add(prediction)
            session.flush()
            session.add(InferenceInput(prediction_id=prediction.id, **input_values))
            ids.append(prediction.id)
    return ids
