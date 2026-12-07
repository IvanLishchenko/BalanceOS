from datetime import datetime, timezone
from uuid import uuid4

from fastapi import APIRouter, HTTPException

from app.database.crud import insert_inference_result, insert_inference_results
from app.schemas import PredictBatchResponse, PredictRequest, PredictResponse
from app.services.model import predict_new_input, predict_one
from app.services.utils import json_safe_features

router = APIRouter(tags=["inference"])


@router.post("/predict", response_model=PredictResponse | PredictBatchResponse)
def predict(request: PredictRequest) -> PredictResponse | PredictBatchResponse:
    """Predict one request or all held-out new_input rows, then save the results."""
    received_at = datetime.now(timezone.utc)
    try:
        if request.mode == "new_input":
            results = predict_new_input()
            rows = []
            for result in results:
                source_id = result["source_id"]
                timestamp_text = result["timestamp"]
                source_timestamp = (
                    datetime.fromisoformat(timestamp_text) if timestamp_text else None
                )
                params = json_safe_features({
                    "mode": "new_input",
                    "source_id": source_id,
                    "timestamp": timestamp_text,
                    "features": result["features"],
                })
                rows.append((
                    {
                        "run_id": result["run_id"],
                        "created_at": received_at,
                        "model_name": result["model_name"],
                        "stage": "inference",
                        "source": "inference",
                        "source_id": source_id,
                        "source_timestamp": source_timestamp,
                        "actual_label": None,
                        "predicted_label": result["predicted_label"],
                        "predicted_category": result["predicted_category"],
                        "predicted_probability": result["predicted_probability"],
                    },
                    {"source_id": source_id, "received_at": received_at, "parameters": params},
                ))
            insert_inference_results(rows)
            return PredictBatchResponse(
                source="inference",
                run_id=results[0]["run_id"],
                count=len(results),
                predictions=[
                    PredictResponse(
                        source="inference",
                        source_id=result["source_id"],
                        predicted_label=result["predicted_label"],
                        predicted_category=result["predicted_category"],
                        predicted_probability=result["predicted_probability"],
                        run_id=result["run_id"],
                    )
                    for result in results
                ],
            )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Could not save inference result to the database.") from exc

    source_id = request.source_id or f"inference-{uuid4()}"
    source_timestamp = request.timestamp

    try:
        prediction = predict_one(request.features or {})
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    params = json_safe_features({
        "mode": request.mode,
        "source_id": source_id,
        "timestamp": source_timestamp.isoformat() if source_timestamp else None,
        "features": request.features,
    })
    try:
        insert_inference_result(
            {
                "run_id": prediction["run_id"],
                "created_at": received_at,
                "model_name": prediction["model_name"],
                "stage": "inference",
                "source": "inference",
                "source_id": source_id,
                "source_timestamp": source_timestamp,
                "actual_label": None,
                "predicted_label": prediction["predicted_label"],
                "predicted_category": prediction["predicted_category"],
                "predicted_probability": prediction["predicted_probability"],
            },
            {
                "source_id": source_id,
                "parameters": params,
            },
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Could not save inference result to the database.") from exc

    return PredictResponse(
        source="inference",
        source_id=source_id,
        predicted_label=prediction["predicted_label"],
        predicted_category=prediction["predicted_category"],
        predicted_probability=prediction["predicted_probability"],
        run_id=prediction["run_id"],
    )
