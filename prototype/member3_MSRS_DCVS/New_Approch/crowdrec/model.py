"""Planting limit, headroom and DCVS (design v1)."""

from __future__ import annotations

import numpy as np

from . import config, data, threshold
from .panel import build, previous_years, reference_area


def suitable(crop: str, district: str, season: str, year: int) -> bool:
    table = data.extent(crop)
    if district not in table.columns:
        return False
    history = table[district][[s == season and y < year for s, y in table.index]]
    return int(history.tail(config.SUITABILITY_LOOKBACK).notna().sum()) >= config.SUITABILITY_MIN_SEASONS


def default_prices(crop: str, season: str, year: int) -> dict | None:
    """Normal price, plus a placeholder forecast until Component 2 is connected."""
    medians = {y: data.harvest_median(crop, season, y) for y in range(year - 6, year)}
    medians = {y: v for y, v in medians.items() if v}
    if len(medians) < config.REFERENCE_SEASONS:
        return None
    years = sorted(medians)[-config.REFERENCE_SEASONS :]
    return {
        "normal": float(np.median([medians[y] for y in years])),
        "normal_years": years,
        "forecast": medians[years[-1]],  # seasonal naive: last observed harvest
        "forecast_year": years[-1],
    }


def evaluate(crop: str, season: str, year: int, current_ha: float, proposed_ha: float, forecast: float | None = None) -> dict | None:
    """Score one crop. Returns None when data are insufficient."""
    reference, price = reference_area(crop, season, year), default_prices(crop, season, year)
    if reference is None or price is None:
        return None
    chosen, frame = threshold.select(crop), build(crop)
    attractiveness = (forecast or price["forecast"]) / price["normal"]
    limit = reference[0] * (chosen["limit_ratio"] if chosen else config.LIMIT_MULTIPLIER)
    ratio = (current_ha + proposed_ha) / limit
    span = config.CROWDING_HIGH - config.CROWDING_LOW
    weight = float(np.clip((ratio - config.CROWDING_LOW) / span, 0, 1))
    crash_ratio = float(frame[frame.crash].price_ratio.median()) if frame.crash.any() else None
    # Crowding can only lower the expected price ratio, never raise it.
    penalty = 0.0 if crash_ratio is None else weight * max(0.0, attractiveness - crash_ratio)
    return {
        "crop": crop,
        "score": round(float(np.clip(50 * (attractiveness - penalty), 0, 100)), 1),
        "score_without_crowding": round(float(np.clip(50 * attractiveness, 0, 100)), 1),
        "limit_ha": round(limit, 1),
        "limit_basis": f"{chosen['model']} model" if chosen else "mean of past area (heuristic)",
        "reference_years": reference[1],
        "current_ha": round(current_ha, 1),
        "headroom_ha": round(limit - current_ha, 1),
        "share_of_limit": round((current_ha + proposed_ha) / limit, 3),
        "crowding_weight": round(weight, 3),
        "forecast_price": round(forecast or price["forecast"], 1),
        "forecast_source": "entered" if forecast else f"placeholder: {price['forecast_year']} harvest",
        "normal_price": round(price["normal"], 1),
        "normal_years": price["normal_years"],
        "history_seasons": int(len(frame)),
        "history_crashes": int(frame.crash.sum()),
    }


def recommend(district: str, season: str, year: int, proposed_ha: float, planted: dict[str, float], forecasts: dict[str, float] | None = None) -> dict:
    ranked, excluded = [], dict(config.NOT_SCORED)
    for crop in config.CROPS:
        if not suitable(crop, district, season, year):
            excluded[crop] = f"not grown in {district} in enough recent {season} seasons"
            continue
        result = evaluate(crop, season, year, planted.get(crop, 0.0), proposed_ha, (forecasts or {}).get(crop))
        if result is None:
            excluded[crop] = "insufficient data"
        else:
            ranked.append(result)
    ranked.sort(key=lambda item: item["score"], reverse=True)
    return {"ranked": ranked, "excluded": excluded}
