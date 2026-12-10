"""Every value here is PROPOSED until tested."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DCS_PATH = ROOT / "Data" / "Vegetable_extent_production (1).xlsx"
PRICE_PATH = ROOT / "Data" / "Vegetable Prices (2).xlsx"
DB_PATH = ROOT / "planted_area.sqlite3"

# crop -> (DCS sheet, HARTI variety). Carrot has no DCS area history.
CROPS = {
    "leeks": ("Leeks", "LEEKS"),
    "tomato": ("Tomatoes", "TOMATOES"),
    "cabbage": ("Cabbages", "CABBAGE"),
    "carrot": (None, "CARROT"),
}
DCS_CROPS = [crop for crop, (sheet, _) in CROPS.items() if sheet]
NOT_SCORED = {"big onion": "needs its own harvest window"}

DOA_PATH = ROOT / "Data" / "curated.cultivation_extent.loaded-rows (1).csv"
# Only complete planting curve available: one season.
CURVE_SEASONS = {("leeks", "Yala"): "2025 Yala"}

FORECAST_PATH = ROOT / "Data" / "member3_forecast_c.json"
FORECAST_MARKETS = ("COLOMBO", "DAMBULLA", "MEEGODA", "NUWARA ELIYA")
NORMAL_WEEK_SPREAD = 2  # weeks either side of the forecast week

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

# Simulation (all assumptions)
SIM_ADOPTION = (0.10, 0.30, 0.50, 0.70)
SIM_BLOCK_HA = 5.0  # land decided in one step
SIM_DEMAND = 1.0  # total land seeking a crop / sum of the planting limits
SIM_RUNS = 20
