from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text
from sklearn.preprocessing import LabelEncoder

from app.config import (
    FEATURES_TABLE,
    ID_COLUMN,
    RAW_TARGET_COLUMN,
    TARGET_COLUMN,
    TIMESTAMP_COLUMN,
    quote_table_name,
)
from app.database.database import engine


def load_labeled_data() -> tuple[pd.DataFrame, pd.Series, dict[int, str]]:
    """Load the Lab 3 feature table and resolve its target labels."""
    data = pd.read_sql(text(f"SELECT * FROM {quote_table_name(FEATURES_TABLE)}"), engine)
    if data.empty:
        raise ValueError(f"Feature table {FEATURES_TABLE} is empty.")
    if ID_COLUMN not in data.columns:
        raise ValueError(f"Feature table must contain {ID_COLUMN!r}.")

    if TARGET_COLUMN in data.columns:
        target = pd.to_numeric(data[TARGET_COLUMN], errors="coerce")
        if target.isna().any():
            raise ValueError(f"Column {TARGET_COLUMN} contains missing or non-numeric values.")
        y = target.astype(int)
        if RAW_TARGET_COLUMN in data.columns:
            pairs = data[[TARGET_COLUMN, RAW_TARGET_COLUMN]].dropna().drop_duplicates()
            label_map = {
                int(code): str(label)
                for code, label in pairs.itertuples(index=False, name=None)
            }
        else:
            label_map = {int(code): str(code) for code in sorted(y.unique())}
        return data, y, label_map

    if RAW_TARGET_COLUMN not in data.columns:
        target_columns = pd.read_sql(
            text(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = 'public' AND table_name = 'digital_behavior'"
            ),
            engine,
        )["column_name"].tolist()
        source_id_column = next(
            (name for name in ("id", "user_id", "source_id") if name in target_columns),
            None,
        )
        if RAW_TARGET_COLUMN not in target_columns or source_id_column is None:
            raise ValueError(
                f"{TARGET_COLUMN} or {RAW_TARGET_COLUMN} must exist in the feature table. "
                "Otherwise public.digital_behavior must contain the target and a matching id."
            )
        labels = pd.read_sql(
            text(
                f'SELECT "{source_id_column}" AS source_id, "{RAW_TARGET_COLUMN}" '
                'FROM public.digital_behavior'
            ),
            engine,
        )
        data = data.merge(labels, on=ID_COLUMN, how="left", validate="many_to_one")

    raw_target = data[RAW_TARGET_COLUMN].astype("string")
    if raw_target.isna().any():
        raise ValueError("Some feature rows do not have a wellbeing_category target.")
    encoder = LabelEncoder()
    encoded = encoder.fit_transform(raw_target.astype(str))
    y = pd.Series(encoded, index=data.index, name=TARGET_COLUMN, dtype=int)
    label_map = {int(code): str(label) for code, label in enumerate(encoder.classes_)}
    return data, y, label_map


def _raw_feature_columns(data: pd.DataFrame) -> list[str]:
    excluded = {ID_COLUMN, TARGET_COLUMN, RAW_TARGET_COLUMN, TIMESTAMP_COLUMN}
    excluded.update(
        column
        for column in data.columns
        if column == "wellbeing_score" or column.endswith("__wellbeing_score")
    )
    columns = [column for column in data.columns if column not in excluded]
    if not columns:
        raise ValueError("No usable feature columns remain after excluding IDs and target leakage.")
    return columns


def _convert_clock_columns(features: pd.DataFrame) -> pd.DataFrame:
    features = features.copy()
    for column in ("first_screen_time", "last_screen_time"):
        if column in features.columns:
            minutes = pd.to_timedelta(
                features[column].astype("string"), errors="coerce"
            ).dt.total_seconds() / 60
            features[column] = minutes
    return features


def prepare_training_features(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str], list[str], dict[str, float]]:
    raw_columns = _raw_feature_columns(data)
    features = _convert_clock_columns(data[raw_columns])
    categorical_columns = features.select_dtypes(
        include=["object", "string", "category", "bool"]
    ).columns.tolist()
    for column in categorical_columns:
        features[column] = features[column].astype("string")
    features = pd.get_dummies(features, columns=categorical_columns, dtype=float)
    features = features.apply(pd.to_numeric, errors="coerce")
    medians = features.median(numeric_only=True).fillna(0.0).to_dict()
    features = features.fillna(medians).fillna(0.0)
    features = features.astype(float)
    return features, raw_columns, categorical_columns, medians


def prepare_inference_features(
    values: dict[str, Any],
    raw_columns: list[str],
    categorical_columns: list[str],
    feature_columns: list[str],
    medians: dict[str, float],
) -> pd.DataFrame:
    missing = [column for column in raw_columns if column not in values]
    if missing:
        raise ValueError("Missing required feature fields: " + ", ".join(missing))

    features = pd.DataFrame([{column: values[column] for column in raw_columns}])
    features = _convert_clock_columns(features)
    for column in categorical_columns:
        if column in features.columns:
            features[column] = features[column].astype("string")
    features = pd.get_dummies(features, columns=categorical_columns, dtype=float)
    features = features.reindex(columns=feature_columns, fill_value=0.0)
    features = features.apply(pd.to_numeric, errors="coerce")
    features = features.fillna(medians).fillna(0.0).astype(float)
    return features


def _json_safe_value(value: Any) -> Any:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.generic):
        return _json_safe_value(value.item())
    if isinstance(value, dict):
        return {str(key): _json_safe_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_value(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def json_safe_features(values: dict[str, Any]) -> dict[str, Any]:
    """Convert nested values into JSON-safe Python values for JSONB/API responses."""
    return {str(key): _json_safe_value(value) for key, value in values.items()}