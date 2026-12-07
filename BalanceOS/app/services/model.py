from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import uuid

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from app.config import MODEL_DIR, RANDOM_STATE, TARGET_COLUMN, ID_COLUMN, TIMESTAMP_COLUMN
from app.database.crud import insert_training_predictions
from app.services.utils import (
    json_safe_features,
    load_labeled_data,
    prepare_training_features,
    prepare_inference_features,
)

MODEL_NAME = "logistic_regression"
ARTIFACT_NAME = "digital_wellbeing_latest.joblib"


def _probability_for_predictions(model: Any, features: pd.DataFrame) -> np.ndarray:
    if not hasattr(model, "predict_proba"):
        return np.full(len(features), np.nan)
    return model.predict_proba(features).max(axis=1)


def train_and_save_model() -> dict[str, Any]:
    data, target, label_map = load_labeled_data()
    if len(data) < 4:
        raise ValueError("At least four labeled rows are needed for a 90/10 split.")

    class_counts = target.value_counts()
    stratify = target if class_counts.min() >= 2 else None
    train_data, new_input_data, y_train, _ = train_test_split(
        data,
        target,
        test_size=0.10,
        random_state=RANDOM_STATE,
        stratify=stratify,
    )

    X_train, raw_columns, categorical_columns, medians = prepare_training_features(train_data)
    feature_columns = X_train.columns.tolist()
    example_row = new_input_data.iloc[0]
    example_timestamp = example_row.get(TIMESTAMP_COLUMN)
    if pd.notna(example_timestamp):
        example_timestamp = pd.to_datetime(example_timestamp, utc=True).isoformat()
    else:
        example_timestamp = None
    predict_request_example = {
        "source_id": str(example_row[ID_COLUMN]),
        "timestamp": example_timestamp,
        "features": json_safe_features(
            {column: example_row[column] for column in raw_columns}
        ),
    }
    imbalance = y_train.value_counts(normalize=True).min() < 0.20
    class_weight = "balanced" if imbalance else None

    model = LogisticRegression(
        max_iter=2000,
        class_weight=class_weight,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    train_predictions = model.predict(X_train)
    probabilities = _probability_for_predictions(model, X_train)
    train_accuracy = float((train_predictions == y_train.to_numpy()).mean())

    run_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc)
    artifact = {
        "model": model,
        "model_name": MODEL_NAME,
        "run_id": run_id,
        "created_at_utc": created_at.isoformat(),
        "target_column": TARGET_COLUMN,
        "raw_feature_columns": raw_columns,
        "categorical_columns": categorical_columns,
        "feature_columns": feature_columns,
        "medians": medians,
        "target_label_mapping": label_map,
        "class_weight": class_weight,
        "new_input_records": [
            {
                "source_id": str(row[ID_COLUMN]),
                "timestamp": (
                    pd.to_datetime(row[TIMESTAMP_COLUMN], utc=True).isoformat()
                    if TIMESTAMP_COLUMN in row and pd.notna(row[TIMESTAMP_COLUMN])
                    else None
                ),
                "features": json_safe_features(
                    {column: row[column] for column in raw_columns}
                ),
            }
            for _, row in new_input_data.iterrows()
        ],
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    versioned_path = MODEL_DIR / f"digital_wellbeing_{run_id}.joblib"
    latest_path = MODEL_DIR / ARTIFACT_NAME
    joblib.dump(artifact, versioned_path)
    joblib.dump(artifact, latest_path)

    ids = train_data[ID_COLUMN].astype(str).tolist()
    source_timestamps = (
        pd.to_datetime(train_data[TIMESTAMP_COLUMN], errors="coerce", utc=True).tolist()
        if TIMESTAMP_COLUMN in train_data.columns
        else [None] * len(train_data)
    )
    rows = []
    for source_id, source_timestamp, actual, predicted, probability in zip(
        ids, source_timestamps, y_train.to_numpy(), train_predictions, probabilities
    ):
        rows.append({
            "run_id": run_id,
            "created_at": created_at,
            "model_name": MODEL_NAME,
            "stage": "training",
            "source": "train",
            "source_id": source_id,
            "source_timestamp": source_timestamp.to_pydatetime()
            if hasattr(source_timestamp, "to_pydatetime") else source_timestamp,
            "actual_label": int(actual),
            "predicted_label": int(predicted),
            "predicted_category": label_map.get(int(predicted), str(predicted)),
            "predicted_probability": float(probability)
            if np.isfinite(probability) else None,
        })
    insert_training_predictions(rows)

    return {
        "status": "trained",
        "run_id": run_id,
        "model_name": MODEL_NAME,
        "records_total": int(len(data)),
        "train_count": int(len(train_data)),
        "new_input_count": int(len(new_input_data)),
        "artifact_path": str(latest_path.resolve()),
        "train_accuracy": train_accuracy,
        "predict_request_example": predict_request_example,
    }


def load_model_artifact() -> dict[str, Any]:
    artifact_path = MODEL_DIR / ARTIFACT_NAME
    if not artifact_path.exists():
        raise FileNotFoundError(
            "No trained model was found. Call POST /train-model before POST /predict."
        )
    artifact = joblib.load(artifact_path)
    if not isinstance(artifact, dict) or "model" not in artifact:
        raise ValueError("The saved model artifact has an unsupported format.")
    return artifact


def predict_one(values: dict[str, Any]) -> dict[str, Any]:
    artifact = load_model_artifact()
    return _predict_with_artifact(artifact, values)


def predict_new_input() -> list[dict[str, Any]]:
    """Predict every held-out row saved with the currently loaded model."""
    artifact = load_model_artifact()
    records = artifact.get("new_input_records")
    if not records:
        raise ValueError("This model has no saved new_input rows. Call POST /train-model first.")
    results = []
    for record in records:
        result = _predict_with_artifact(artifact, record["features"])
        results.append({**record, **result})
    return results


def _predict_with_artifact(artifact: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
    features = prepare_inference_features(
        values,
        artifact["raw_feature_columns"],
        artifact["categorical_columns"],
        artifact["feature_columns"],
        artifact["medians"],
    )
    model = artifact["model"]
    predicted_label = int(model.predict(features)[0])
    probability = _probability_for_predictions(model, features)[0]
    mapping = {int(key): value for key, value in artifact["target_label_mapping"].items()}
    return {
        "run_id": artifact["run_id"],
        "model_name": artifact["model_name"],
        "predicted_label": predicted_label,
        "predicted_category": mapping.get(predicted_label, str(predicted_label)),
        "predicted_probability": float(probability) if np.isfinite(probability) else None,
    }
