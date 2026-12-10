"""Does updating recommendations after each commitment reduce crowding?

Land arrives in blocks. A share of blocks (the adoption rate) follows one of the
recommendation strategies; the rest follow an assumed behaviour. This measures
planting above the limits, not prices or crashes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import allocator, config, data, model

STRATEGIES = ["price only", "price + suitability", "dynamic allocator"]
OTHERS = ["by habit", "chasing price"]


def scenario(season: str, year: int, horizon: int | None) -> dict:
    """Fixed inputs: scorable crops, limits, price ratios and district gates."""
    crops = {}
    for crop in config.CROPS:
        result = model.evaluate(crop, season, year, 0.0, horizon=horizon)
        if result:
            crops[crop] = {
                "limit": result["limit_ha"],
                "attractiveness": result["forecast_price"] / result["normal_price"],
                "crash": model.crash_price_ratio(crop),
            }
    # Districts are drawn in proportion to their recent planted area of DCS crops.
    area = None
    for crop in config.DCS_CROPS:
        table = data.extent(crop)
        recent = table[[s == season and y < year for s, y in table.index]].tail(config.REFERENCE_SEASONS)
        values = recent.mean().drop("National Total").fillna(0)
        area = values if area is None else area.add(values, fill_value=0)
    gate = {d: [c for c in crops if model.suitable(c, d, season, year)] for d in area[area > 0].index}
    gate = {d: allowed for d, allowed in gate.items() if allowed}
    weights = area[list(gate)].to_numpy(dtype=float)
    return {"crops": crops, "gate": gate, "districts": list(gate), "weights": weights / weights.sum()}


def _pick(rng, names: list[str], weights: list[float]) -> str:
    w = np.array(weights, dtype=float)
    return names[rng.choice(len(names), p=w / w.sum())]


def run_once(setup: dict, strategy: str, adoption: float, others: str, sees_all: bool, demand: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    crops = setup["crops"]
    blocks = int(round(demand * sum(c["limit"] for c in crops.values()) / config.SIM_BLOCK_HA))
    districts = rng.choice(len(setup["districts"]), size=blocks, p=setup["weights"])
    # An exact adoption share, in random order.
    adopts = rng.permutation(np.arange(blocks) < round(adoption * blocks))
    planted = {c: 0.0 for c in crops}
    visible = {c: 0.0 for c in crops}  # what the system knows about
    gained = []
    for district_index, adopter in zip(districts, adopts):
        allowed = setup["gate"][setup["districts"][district_index]]
        ratios = [crops[c]["attractiveness"] for c in allowed]
        if not adopter:
            if others == "by habit":
                choice = _pick(rng, allowed, [crops[c]["limit"] for c in allowed])
            else:
                choice = allowed[int(np.argmax(ratios))]
        elif strategy == "price only":
            choice = max(crops, key=lambda c: crops[c]["attractiveness"])
        elif strategy == "price + suitability":
            choice = allowed[int(np.argmax(ratios))]
        else:
            items = []
            for c in allowed:
                share = (visible[c] + config.SIM_BLOCK_HA) / crops[c]["limit"]
                score, _ = model.score(crops[c]["attractiveness"], share, crops[c]["crash"])
                items.append({"crop": c, "share_of_limit": share, "score": score})
            choice = allocator.order(items)[0]["crop"]
        planted[choice] += config.SIM_BLOCK_HA
        if adopter or sees_all:
            visible[choice] += config.SIM_BLOCK_HA
        if adopter:
            gained.append(crops[choice]["attractiveness"])
    total_limit = sum(c["limit"] for c in crops.values())
    excess = sum(max(0.0, planted[c] - crops[c]["limit"]) for c in crops)
    return {
        "excess_pct": 100 * excess / total_limit,
        "worst_share_pct": 100 * max(planted[c] / crops[c]["limit"] for c in crops),
        "adopter_price_ratio": float(np.mean(gained)) if gained else np.nan,
    }


def compare(season="Maha", year=2027, horizon=None, demand=config.SIM_DEMAND, runs=config.SIM_RUNS, sees_all=True) -> pd.DataFrame:
    setup = scenario(season, year, horizon)
    rows = []
    for others in OTHERS:
        for adoption in config.SIM_ADOPTION:
            for strategy in STRATEGIES:
                results = pd.DataFrame(
                    [run_once(setup, strategy, adoption, others, sees_all, demand, seed) for seed in range(runs)]
                )
                rows.append({"others": others, "adoption": adoption, "strategy": strategy, **results.mean().to_dict()})
    return pd.DataFrame(rows)
