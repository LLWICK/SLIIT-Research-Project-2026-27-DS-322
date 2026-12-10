"""DoA monthly planting progress: targets, planting curve and districts."""

from __future__ import annotations

from datetime import date
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config


@lru_cache(maxsize=1)
def rows() -> pd.DataFrame:
    frame = pd.read_csv(config.DOA_PATH, parse_dates=["as_of_date", "report_date"])
    frame["season"] = frame.season_label.str.split().str[-1]
    # "2024/25 Maha" is harvested in 2025; "2025 Yala" in 2025.
    frame["year"] = frame.season_label.str[:4].astype(int) + (frame.season == "Maha")
    return frame


def target(crop: str, season: str, year: int) -> dict | None:
    """Latest national target for this crop and season, up to the target year."""
    r = rows()
    r = r[(r.region_level == "national") & (r.crop_code == crop) & (r.season == season) & (r.year <= year)]
    r = r.dropna(subset=["target_ha"]).sort_values(["year", "as_of_date"])
    if r.empty:
        return None
    last = r.iloc[-1]
    return {"hectares": float(last.target_ha), "season_label": last.season_label}


def planting_curve(crop: str, season: str) -> dict | None:
    """Share of the final area planted by each report date, from the one season
    configured as complete. Illustrative: a single season."""
    label = config.CURVE_SEASONS.get((crop, season))
    if label is None:
        return None
    r = rows()
    r = r[(r.region_level == "national") & (r.crop_code == crop) & (r.season_label == label)]
    r = r.dropna(subset=["achievement_ha"]).sort_values("as_of_date")
    return {
        "season_label": label,
        "days": [d.dayofyear for d in r.as_of_date],
        "shares": (r.achievement_ha / r.achievement_ha.iloc[-1]).tolist(),
    }


def projected_total(crop: str, season: str, planted_ha: float, as_of: date) -> dict | None:
    """Season total implied by the area planted by `as_of`. None before the first
    report date of the curve, or where no curve exists."""
    curve = planting_curve(crop, season)
    day = as_of.timetuple().tm_yday
    if curve is None or planted_ha <= 0 or day < curve["days"][0]:
        return None
    share = float(np.interp(day, curve["days"], curve["shares"]))
    return {"hectares": planted_ha / share, "share": share, "season_label": curve["season_label"]}


def grows(crop: str, district: str) -> bool:
    """True if any DoA report shows planted area for the crop in the district."""
    key = district.replace(" ", "").lower()
    r = rows()
    r = r[(r.crop_code == crop) & (r.region_level == "area") & (r.achievement_ha > 0)]
    return key in set(r.region_name.str.replace(" ", "").str.lower())
