"""Component 2 price forecasts, compared with normal prices for the same weeks."""

from __future__ import annotations

import json
from datetime import date
from functools import lru_cache

import numpy as np

from . import config, data


@lru_cache(maxsize=1)
def _all() -> list[dict]:
    if not config.FORECAST_PATH.exists():
        return []
    return json.loads(config.FORECAST_PATH.read_text())["forecasts"]


def horizons() -> list[int]:
    return sorted({f["horizon_weeks"] for f in _all()})


def _geometric_mean(values: list[float]) -> float:
    return float(np.exp(np.mean(np.log(values))))


def outlook(crop: str, horizon: int) -> dict | None:
    """Forecast across the forecast markets, with its normal price. None if the
    crop has no forecast or there is too little price history for those weeks."""
    found = [f for f in _all() if f["crop"] == crop and f["horizon_weeks"] == horizon]
    if not found:
        return None
    week = date.fromisoformat(found[0]["forecast_week"])
    iso_year, iso_week = week.isocalendar()[:2]
    series = data.prices(config.FORECAST_MARKETS)[crop]
    medians = []
    for year in range(iso_year - config.REFERENCE_SEASONS, iso_year):
        centre = year * 52 + iso_week - 1
        window = series.loc[centre - config.NORMAL_WEEK_SPREAD : centre + config.NORMAL_WEEK_SPREAD]
        if len(window):
            medians.append(float(window.median()))
    if len(medians) < config.REFERENCE_SEASONS:
        return None
    return {
        "forecast": _geometric_mean([f["predicted_price"] for f in found]),
        # A price cannot be negative, so negative lower bounds are shown as 0.
        "lower": float(np.mean([max(0.0, f["lower_price"]) for f in found])),
        "upper": float(np.mean([f["upper_price"] for f in found])),
        "normal": float(np.median(medians)),
        "week": found[0]["forecast_week"],
        "issued": found[0]["forecast_issue_week"],
    }
