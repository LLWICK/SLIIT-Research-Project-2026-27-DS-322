"""Every value here is PROPOSED until tested."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DCS_PATH = ROOT / "Data" / "Vegetable_extent_production (1).xlsx"
PRICE_PATH = ROOT / "Data" / "Vegetable Prices (2).xlsx"
DB_PATH = ROOT / "planted_area.sqlite3"

# crop -> (DCS sheet, HARTI variety). Carrot has no area history; Big Onion
# needs its own harvest window, so neither is scored yet.
CROPS = {
    "leeks": ("Leeks", "LEEKS"),
    "tomato": ("Tomatoes", "TOMATOES"),
    "cabbage": ("Cabbages", "CABBAGE"),
}
NOT_SCORED = {
    "carrot": "no planted-area history",
    "big onion": "needs its own harvest window",
}

HARVEST_WEEKS = {"Maha": (1, 13), "Yala": (27, 43)}  # assumption
MIN_HARVEST_WEEKS = 8
MIN_PRIOR_WEEKS = 40
CRASH_RATIO = 0.70  # harvest median / previous 52-week median

REFERENCE_SEASONS = 3  # reference area and normal price
LIMIT_MULTIPLIER = 1.0

SUITABILITY_LOOKBACK = 5
SUITABILITY_MIN_SEASONS = 3

# Threshold models
CRASH_PROBABILITY_LIMIT = 0.5  # crash level for the logistic model
FIT_RIDGE = 1.0
MIN_TRAIN_SEASONS = 8  # before a model is tested on the next season
PUBLICATION_LAG_SEASONS = 1  # assume the latest season's area is not yet published
MIN_SKILL = 0.10  # required improvement over ignoring area

# Crowding weight: 0 at or below LOW, 1 at or above HIGH.
CROWDING_LOW = 0.80
CROWDING_HIGH = 1.20
