"""Load DCS area and HARTI wholesale prices. Missing values stay missing."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import config


@lru_cache(maxsize=None)
def extent(crop: str) -> pd.DataFrame:
    """Area (ha) by district. Index: (season, year). Blank or zero is missing."""
    table = pd.read_excel(config.DCS_PATH, sheet_name=config.CROPS[crop][0], header=None)
    years = table.iloc[2, 1:].ffill()
    measures = table.iloc[3, 1:].ffill()
    seasons = table.iloc[4, 1:]
    first = table.index[table.iloc[:, 0] == "National Total"][0]
    rows = table.loc[first:]
    rows = rows[rows.iloc[:, 0].notna()]
    rows = rows[~rows.iloc[:, 0].astype(str).str.startswith("Source")]
    columns = {}
    for position, (year, measure, season) in enumerate(zip(years, measures, seasons), start=1):
        if measure == "Extent" and season in config.HARVEST_WEEKS:
            values = pd.to_numeric(rows.iloc[:, position].astype(str).str.replace(",", ""), errors="coerce")
            columns[(season, int(year))] = values.where(values > 0).to_numpy()
    return pd.DataFrame(columns, index=rows.iloc[:, 0].to_numpy()).T.sort_index()


@lru_cache(maxsize=None)
def prices(markets: tuple[str, ...] | None = None) -> dict[str, pd.Series]:
    """Weekly wholesale price per crop: geometric mean across locations (all, or `markets`).

    Index is year * 52 + week - 1, so consecutive weeks are consecutive numbers.
    """
    sheet = pd.read_excel(config.PRICE_PATH, sheet_name="Wholesale - W", header=3)
    sheet.columns = ["year", "location", "variety", *sheet.columns[3:]]
    sheet["year"] = pd.to_numeric(sheet["year"], errors="coerce")
    sheet = sheet.dropna(subset=["year"])
    sheet["variety"] = sheet["variety"].astype(str).str.strip().str.upper()
    if markets:
        sheet = sheet[sheet["location"].astype(str).str.strip().str.upper().isin(markets)]
    weeks = [c for c in sheet.columns if str(c).startswith("W") and str(c)[1:].isdigit()]
    long = sheet.melt(["year", "variety"], weeks, "week", "price")
    long["price"] = pd.to_numeric(long["price"], errors="coerce")
    long = long[long["price"] > 0]
    long["index"] = long["year"].astype(int) * 52 + long["week"].str[1:].astype(int) - 1
    return {
        crop: long[long["variety"] == variety].groupby("index")["price"].apply(lambda s: float(np.exp(np.log(s).mean())))
        for crop, (_, variety) in config.CROPS.items()
    }


def harvest_median(crop: str, season: str, year: int) -> float | None:
    first, last = config.HARVEST_WEEKS[season]
    window = prices()[crop].loc[year * 52 + first - 1 : year * 52 + last - 1]
    return float(window.median()) if len(window) >= config.MIN_HARVEST_WEEKS else None


def prior_median(crop: str, season: str, year: int) -> float | None:
    start = year * 52 + config.HARVEST_WEEKS[season][0] - 1
    window = prices()[crop].loc[start - 52 : start - 1]
    return float(window.median()) if len(window) >= config.MIN_PRIOR_WEEKS else None
