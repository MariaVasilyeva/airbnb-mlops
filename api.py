import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel


MODEL_PATH = Path("/app/artifacts/model.pkl")


class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float
    bedrooms: float
    beds: float
    minimum_nights: int
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    with MODEL_PATH.open("rb") as file:
        app.state.pipeline = pickle.load(file)
    yield


app = FastAPI(title="Airbnb Price API", lifespan=lifespan)


@app.post("/predict")
def predict(listing: Listing, request: Request):
    features = pd.DataFrame([listing.model_dump()])
    prediction = request.app.state.pipeline.predict(features)[0]
    return {"prediction": float(prediction)}