"""Run the threshold models and print the results.

python scripts/run_models.py                       all crops, all models
python scripts/run_models.py --crop leeks
python scripts/run_models.py --model "ridge pooled"
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crowdrec import config, panel, threshold  # noqa: E402

parser = argparse.ArgumentParser(description="Compare seasonal threshold models.")
parser.add_argument("--crop", choices=config.DCS_CROPS)
parser.add_argument("--model", choices=threshold.MODELS)
parser.add_argument("--year", type=int, default=2027, help="harvest year for the limit in hectares")
args = parser.parse_args()

for crop in [args.crop] if args.crop else config.DCS_CROPS:
    frame = panel.build(crop)
    print(f"\n{crop.upper()}: {len(frame)} seasons, {int(frame.crash.sum())} crashes")
    print(f"{'model':<16}{'skill':>7}{'tested':>8}  {'Maha limit':>11}{'Yala limit':>11}  reason")
    for result in threshold.compare(crop):
        if args.model and result["model"] != args.model:
            continue
        limits = []
        for season in config.HARVEST_WEEKS:
            reference = panel.reference_area(crop, season, args.year)
            ok = result["usable"] and reference
            limits.append(f"{reference[0] * result['limit_ratio']:.0f} ha" if ok else "-")
        skill = "-" if result["skill"] is None else f"{result['skill']:.2f}"
        print(f"{result['model']:<16}{skill:>7}{result['test_seasons']:>8}  {limits[0]:>11}{limits[1]:>11}  {result['reason']}")
