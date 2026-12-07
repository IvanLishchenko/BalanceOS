from fastapi import APIRouter, HTTPException

from app.schemas import TrainResponse
from app.services.model import train_and_save_model

router = APIRouter(tags=["training"])


@router.post("/train-model", response_model=TrainResponse)
def train_model() -> TrainResponse:
    """Train a model from the feature table and log its training predictions."""
    try:
        return TrainResponse(**train_and_save_model())
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc