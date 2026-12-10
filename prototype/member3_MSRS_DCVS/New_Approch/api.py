"""REST API. Run from this folder: uvicorn api:app --reload"""

from datetime import date
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from crowdrec import config, model, store

app = FastAPI(title="Crowd-aware crop recommender")
Season = Literal["Maha", "Yala"]


class Report(BaseModel):
    hectares: float = Field(ge=0)
    as_of: date


class Commitment(BaseModel):
    farmer: str = Field(min_length=1)
    district: str = Field(min_length=1)
    crop: str
    season: Season
    year: int
    hectares: float = Field(gt=0)


def _check(crop: str) -> None:
    if crop not in config.CROPS:
        raise HTTPException(status_code=404, detail=f"unknown crop: {crop}")


@app.get("/recommendations")
def recommendations(district: str, season: Season, year: int, area_ha: float = 1.0, horizon: int | None = None) -> dict:
    return model.recommend(district, season, year, area_ha, store.reports(season, year), store.committed(season, year), horizon)


@app.put("/planted-area/{crop}/{season}/{year}")
def put_planted_area(crop: str, season: Season, year: int, body: Report) -> dict:
    _check(crop)
    store.set_report(crop, season, year, body.hectares, body.as_of)
    return {"crop": crop, "hectares": body.hectares, "as_of": body.as_of}


@app.post("/commitments", status_code=201)
def post_commitment(body: Commitment) -> dict:
    _check(body.crop)
    return {"id": store.add_commitment(**body.model_dump())}


@app.delete("/commitments/{commitment_id}")
def delete_commitment(commitment_id: int) -> dict:
    if not store.cancel_commitment(commitment_id):
        raise HTTPException(status_code=404, detail="commitment not found")
    return {"cancelled": commitment_id}
