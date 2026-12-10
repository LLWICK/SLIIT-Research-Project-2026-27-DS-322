"""REST API. Run from this folder: uvicorn api:app --reload"""

from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from crowdrec import config, model, store

app = FastAPI(title="Crowd-aware crop recommender")
Season = Literal["Maha", "Yala"]


class PlantedArea(BaseModel):
    hectares: float = Field(ge=0)


@app.get("/recommendations")
def recommendations(district: str, season: Season, year: int, area_ha: float = 1.0) -> dict:
    return model.recommend(district, season, year, area_ha, store.planted(season, year))


@app.put("/planted-area/{crop}/{season}/{year}")
def put_planted_area(crop: str, season: Season, year: int, body: PlantedArea) -> dict:
    if crop not in config.CROPS:
        raise HTTPException(status_code=404, detail=f"unknown crop: {crop}")
    store.set_planted(crop, season, year, body.hectares)
    return store.planted(season, year)
