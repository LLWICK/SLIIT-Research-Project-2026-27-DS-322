"""Planting limit, expected season total, headroom and DCVS (design v1)."""

from __future__ import annotations

from datetime import date
from functools import lru_cache

import numpy as np

from . import allocator, config, data, doa, forecasts, threshold
from .panel import reference_area


def suitable(crop: str, district: str, season: str, year: int) -> bool:
    if crop not in config.DCS_CROPS:  # no DCS history, so use DoA district records
        return doa.grows(crop, district)
    table = data.extent(crop)
    if district not in table.columns:
        return False
    history = table[district][[s == season and y < year for s, y in table.index]]
    return int(history.tail(config.SUITABILITY_LOOKBACK).notna().sum()) >= config.SUITABILITY_MIN_SEASONS


def default_prices(crop: str, season: str, year: int) -> dict | None:
    """Normal harvest-window price, plus a placeholder (last observed harvest)."""
    medians = {y: data.harvest_median(crop, season, y) for y in range(year - 6, year)}
    medians = {y: v for y, v in medians.items() if v}
    if len(medians) < config.REFERENCE_SEASONS:
        return None
    years = sorted(medians)[-config.REFERENCE_SEASONS :]
    return {"normal": float(np.median([medians[y] for y in years])), "forecast": medians[years[-1]], "forecast_year": years[-1]}


@lru_cache(maxsize=None)
def crash_price_ratio(crop: str) -> float | None:
    """Typical harvest price / previous-year price in past crash seasons."""
    ratios = []
    for season in config.HARVEST_WEEKS:
        for year in range(2000, 2040):
            harvest, prior = data.harvest_median(crop, season, year), data.prior_median(crop, season, year)
            if harvest and prior and harvest / prior < config.CRASH_RATIO:
                ratios.append(harvest / prior)
    return float(np.median(ratios)) if ratios else None


def limit_for(crop: str, season: str, year: int) -> dict | None:
    """A fitted model if one passes, else the DoA target, else the DCS average."""
    has_dcs = crop in config.DCS_CROPS
    reference = reference_area(crop, season, year) if has_dcs else None
    chosen = threshold.select(crop) if has_dcs else None
    if chosen and reference:
        return {"hectares": reference[0] * chosen["limit_ratio"], "basis": f"{chosen['model']} model", "source": "DCS"}
    target = doa.target(crop, season, year)
    if target:
        return {"hectares": target["hectares"], "basis": f"DoA target, {target['season_label']}", "source": "DoA"}
    if reference:
        years = ", ".join(map(str, reference[1]))
        return {"hectares": reference[0] * config.LIMIT_MULTIPLIER, "basis": f"DCS average of {years}", "source": "DCS"}
    return None


def expected_total(crop: str, season: str, planted_ha: float, as_of: date, committed_ha: float) -> dict:
    """The larger of: projected season total, and area already planted or committed.
    A projection already includes later planting, so commitments are not added to it."""
    floor = planted_ha + committed_ha
    projection = doa.projected_total(crop, season, planted_ha, as_of)
    if projection and projection["hectares"] > floor:
        note = f"projected from {projection['share']:.0%} planted, using {projection['season_label']} only (illustrative)"
        return {"hectares": projection["hectares"], "note": note}
    return {"hectares": floor, "note": "planted so far plus commitments"}


def score(attractiveness: float, share_of_limit: float, crash: float | None) -> tuple[float, float]:
    """DCVS (50 = normal market) and the crowding weight behind it."""
    span = config.CROWDING_HIGH - config.CROWDING_LOW
    weight = float(np.clip((share_of_limit - config.CROWDING_LOW) / span, 0, 1))
    # Crowding can only lower the expected price ratio, never raise it.
    penalty = 0.0 if crash is None else weight * max(0.0, attractiveness - crash)
    return float(np.clip(50 * (attractiveness - penalty), 0, 100)), weight


def evaluate(crop, season, year, proposed_ha, planted_ha=0.0, as_of=None, committed_ha=0.0, horizon=None) -> dict | None:
    """Score one crop. `horizon` selects the Component 2 forecast; None uses the
    placeholder. The two are never mixed in one ranking, so a crop without a
    forecast is not scored when forecasts are requested."""
    limit = limit_for(crop, season, year)
    price = forecasts.outlook(crop, horizon) if horizon else default_prices(crop, season, year)
    if limit is None or price is None:
        return None
    source = f"Component 2, week of {price['week']}" if horizon else f"placeholder: {price['forecast_year']} harvest"
    total = expected_total(crop, season, planted_ha, as_of or date.today(), committed_ha)
    attractiveness = price["forecast"] / price["normal"]
    ratio = (total["hectares"] + proposed_ha) / limit["hectares"]
    value, weight = score(attractiveness, ratio, crash_price_ratio(crop))
    return {
        "crop": crop,
        "score": round(value, 1),
        "score_without_crowding": round(float(np.clip(50 * attractiveness, 0, 100)), 1),
        "limit_ha": round(limit["hectares"], 1),
        "limit_basis": limit["basis"],
        "area_source": limit["source"],
        "planted_ha": round(planted_ha, 1),
        "committed_ha": round(committed_ha, 1),
        "expected_total_ha": round(total["hectares"], 1),
        "total_basis": total["note"],
        "headroom_ha": round(limit["hectares"] - total["hectares"], 1),
        "share_of_limit": round(ratio, 3),
        "crowding_weight": round(weight, 3),
        "forecast_price": round(price["forecast"], 1),
        "forecast_range": [round(price["lower"], 1), round(price["upper"], 1)] if "lower" in price else None,
        "forecast_source": source,
        "normal_price": round(price["normal"], 1),
    }


def recommend(district, season, year, proposed_ha, reports=None, committed=None, horizon=None) -> dict:
    """`reports`: {crop: (planted_ha, as_of)}. `committed`: {crop: hectares}."""
    ranked, excluded = [], dict(config.NOT_SCORED)
    for crop in config.CROPS:
        if not suitable(crop, district, season, year):
            excluded[crop] = f"no record of enough {season} cultivation in {district}"
            continue
        planted_ha, as_of = (reports or {}).get(crop, (0.0, None))
        result = evaluate(crop, season, year, proposed_ha, planted_ha, as_of, (committed or {}).get(crop, 0.0), horizon)
        if result is None:
            excluded[crop] = f"no planting limit, forecast or price history for {season}"
        else:
            ranked.append(result)
    return {"ranked": allocator.order(ranked), "excluded": excluded}
