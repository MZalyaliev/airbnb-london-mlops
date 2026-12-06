import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from src.preprocessing import NUMERIC


class Listing(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    listing_id: str = Field(min_length=1)
    latitude: float | None = Field(ge=-90, le=90)
    longitude: float | None = Field(ge=-180, le=180)
    accommodates: int | None = Field(ge=0)
    bathrooms: float | None = Field(default=None, ge=0)
    bedrooms: float | None = Field(default=None, ge=0)
    beds: float | None = Field(default=None, ge=0)
    minimum_nights: int | None = Field(default=None, ge=0)
    neighbourhood_cleansed: str | None
    property_type: str | None
    room_type: str | None


class Prediction(BaseModel):
    price_gbp: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.getenv("MODEL_PATH", "artifacts/model.pkl"))
    with path.open("rb") as file:
        app.state.pipeline = pickle.load(file)
    if not callable(getattr(app.state.pipeline, "predict", None)):
        raise TypeError(f"{path} does not contain a prediction pipeline")
    yield


app = FastAPI(title="Airbnb London", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(listing: Listing, request: Request) -> Prediction:
    frame = pd.DataFrame([listing.model_dump()]).astype(dict.fromkeys(NUMERIC, float))
    price = request.app.state.pipeline.predict(frame)[0]
    return Prediction(price_gbp=float(price))
