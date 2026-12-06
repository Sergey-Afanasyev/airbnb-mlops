import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field


MODEL_PATH = Path(os.getenv('MODEL_PATH', 'artifacts/model.pkl'))


@asynccontextmanager
async def lifespan(app: FastAPI):
    with MODEL_PATH.open('rb') as file:
        app.state.model = pickle.load(file)
    yield


app = FastAPI(title='Airbnb London Price Prediction', lifespan=lifespan)


class ListingInput(BaseModel):
    model_config = ConfigDict(extra='forbid')

    latitude: float = Field(ge=-90, le=90, allow_inf_nan=False)
    longitude: float = Field(ge=-180, le=180, allow_inf_nan=False)
    accommodates: int = Field(ge=1)
    bathrooms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    bedrooms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    beds: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    minimum_nights: int = Field(ge=1)
    neighbourhood_cleansed: str = Field(min_length=1)
    property_type: str = Field(min_length=1)
    room_type: str = Field(min_length=1)


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.post('/predict')
def predict(listing: ListingInput):
    features = pd.DataFrame([listing.model_dump()])
    price = app.state.model.predict(features)[0]
    return {'predicted_price_gbp': round(float(price), 2)}
