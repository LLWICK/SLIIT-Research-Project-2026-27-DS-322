"""Compare recommendation strategies at different adoption rates.

python scripts/run_simulation.py                      Maha 2027, 12-week forecasts
python scripts/run_simulation.py --prices placeholder
python scripts/run_simulation.py --demand 1.2
python scripts/run_simulation.py --app-only           system cannot see non-adopters
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from crowdrec import config, simulate  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--season", choices=list(config.HARVEST_WEEKS), default="Maha")
parser.add_argument("--year", type=int, default=2027)
parser.add_argument("--prices", choices=["forecast", "placeholder"], default="forecast")
parser.add_argument("--demand", type=float, default=config.SIM_DEMAND)
parser.add_argument("--app-only", action="store_true")
args = parser.parse_args()

horizon = 12 if args.prices == "forecast" else None
setup = simulate.scenario(args.season, args.year, horizon)
table = simulate.compare(args.season, args.year, horizon, args.demand, sees_all=not args.app_only)

print(f"SIMULATION, {args.season} {args.year}, {args.prices} prices, demand {args.demand:g} x limits")
for crop, info in setup["crops"].items():
    print(f"  {crop:<8} limit {info['limit']:>6.0f} ha   price ratio {info['attractiveness']:.2f}")
for column, title in [
    ("excess_pct", "Planting above limits (% of total limit, lower is better)"),
    ("adopter_price_ratio", "Mean price ratio of crops given to adopters (higher is better)"),
]:
    print(f"\n{title}")
    wide = table.pivot_table(index=["others", "adoption"], columns="strategy", values=column)
    print(wide[simulate.STRATEGIES].round(2).to_string())

output = ROOT / "results" / f"simulation_{args.season}{args.year}_{args.prices}_d{args.demand:g}{'_apponly' if args.app_only else ''}.csv"
output.parent.mkdir(exist_ok=True)
table.to_csv(output, index=False)
print(f"\nSaved: {output.relative_to(ROOT)}")
