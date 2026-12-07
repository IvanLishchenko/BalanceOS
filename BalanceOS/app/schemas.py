from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class TrainResponse(BaseModel):
    status: str
    run_id: str
    model_name: str
    records_total: int
    train_count: int
    new_input_count: int
    artifact_path: str
    train_accuracy: float
    predict_request_example: dict[str, Any]


class PredictRequest(BaseModel):
    mode: Literal["single", "new_input"] = "single"
    source_id: str | None = None
    timestamp: datetime | None = None
    features: dict[str, Any] | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def check_features(self) -> "PredictRequest":
        if self.mode == "single" and self.features is None:
            raise ValueError("features are required when mode is 'single'.")
        if self.mode == "new_input" and self.features is not None:
            raise ValueError("features must be omitted when mode is 'new_input'.")
        return self


class PredictResponse(BaseModel):
    source: str
    source_id: str
    predicted_label: int
    predicted_category: str | None
    predicted_probability: float | None
    run_id: str


class PredictBatchResponse(BaseModel):
    source: str
    run_id: str
    count: int
    predictions: list[PredictResponse]
