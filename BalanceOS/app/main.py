from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.database.init_db import initialize_database
from app.endpoints.inference import router as inference_router
from app.endpoints.training import router as training_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_database()
    yield


app = FastAPI(
    title="BalanceOS model API",
    description="Train a digital-wellbeing classifier and request predictions.",
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(training_router)
app.include_router(inference_router)
