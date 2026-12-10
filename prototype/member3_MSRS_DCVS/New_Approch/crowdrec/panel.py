"""One row per past season with both area and price."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import config, data


def previous_years(crop: str, season: str, year: int) -> list[int]:
    """Latest years before `year` that have a national area for this season."""
    national = data.extent(crop)["National Total"].dropna()
    years = [y for s, y in national.index if s == season and y < year]
    return years[-config.REFERENCE_SEASONS :]


def reference_area(crop: str, season: str, year: int) -> tuple[float, list[int]] | None:
    years = previous_years(crop, season, year)
    if len(years) < config.REFERENCE_SEASONS:
        return None
    national = data.extent(crop)["National Total"]
    return float(np.mean([national[(season, y)] for y in years])), years


@lru_cache(maxsize=None)
def build(crop: str) -> pd.DataFrame:
    rows = []
    national = data.extent(crop)["National Total"].dropna()
    for (season, year), area in national.items():
        reference = reference_area(crop, season, year)
        harvest, prior = data.harvest_median(crop, season, year), data.prior_median(crop, season, year)
        if reference and harvest and prior:
            rows.append((season, year, area / reference[0], harvest / prior))
    frame = pd.DataFrame(rows, columns=["season", "year", "area_ratio", "price_ratio"])
    frame["crash"] = frame.price_ratio < config.CRASH_RATIO
    return frame
