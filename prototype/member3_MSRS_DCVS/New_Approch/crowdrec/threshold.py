"""Seasonal threshold models, compared on past-only (walk-forward) forecasts.

A model supplies a planting limit only if it beats the no-area baseline, its
relationship points the expected way (more area, lower price) and the limit
lies inside the range of area ratios already observed.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import config, panel

SEASON_ORDER = {"Maha": 0, "Yala": 1}


def history(crop: str) -> pd.DataFrame:
    frame = panel.build(crop).copy()
    frame["time"] = frame.year * 2 + frame.season.map(SEASON_ORDER)
    return frame.sort_values("time").reset_index(drop=True)


def _line(x: np.ndarray, y: np.ndarray, groups: np.ndarray, size: int) -> np.ndarray:
    """Ridge fit: one intercept per group and one shared, penalised area slope."""
    design = np.column_stack([np.eye(size)[groups], x])
    penalty = np.diag([1e-6] * size + [config.FIT_RIDGE])
    return np.linalg.solve(design.T @ design + penalty, design.T @ y)


def _logistic(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones_like(x), x])
    penalty = np.diag([1e-6, config.FIT_RIDGE])
    weights = np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-design @ weights))
        hessian = (design * (p * (1 - p))[:, None]).T @ design + penalty
        weights += np.linalg.solve(hessian, design.T @ (y - p) - penalty @ weights)
    return weights


def _isotonic(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Best non-increasing step fit (pool adjacent violators)."""
    order = np.argsort(x, kind="stable")
    blocks: list[list[float]] = []  # [mean, count]
    for value in y[order]:
        blocks.append([float(value), 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            mean, count = blocks.pop()
            previous = blocks[-1]
            total = previous[1] + count
            blocks[-1] = [(previous[0] * previous[1] + mean * count) / total, total]
    return x[order], np.concatenate([[mean] * int(count) for mean, count in blocks])


def _predict(name: str, train: pd.DataFrame, area: float, crop_index: int) -> float:
    """Predicted log price ratio, or crash probability for the logistic model."""
    x = np.log(train.area_ratio.to_numpy())
    price = np.log(train.price_ratio.to_numpy())
    if name == "logistic crash":
        a, b = _logistic(x, train.crash.to_numpy(dtype=float))
        return float(1 / (1 + np.exp(-(a + b * area))))
    if name == "isotonic":
        steps_x, steps_y = _isotonic(x, price)
        return float(np.interp(area, steps_x, steps_y))
    pooled = name == "ridge pooled"
    groups = train.group.to_numpy() if pooled else np.zeros(len(train), dtype=int)
    weights = _line(x, price, groups, len(config.DCS_CROPS) if pooled else 1)
    return float(weights[crop_index if pooled else 0] + weights[-1] * area)


MODELS = ["ridge", "ridge pooled", "logistic crash", "isotonic"]


def _training_data(name: str, crop: str) -> pd.DataFrame:
    crops = list(config.DCS_CROPS) if name == "ridge pooled" else [crop]
    return pd.concat([history(c).assign(group=config.DCS_CROPS.index(c)) for c in crops], ignore_index=True)


def _skill(name: str, crop: str) -> tuple[float | None, int]:
    """1 - model error / baseline error, using only earlier, published seasons."""
    own, data = history(crop), _training_data(name, crop)
    crop_index = config.DCS_CROPS.index(crop)
    errors, base_errors = [], []
    for row in own.itertuples():
        known = data[data.time < row.time - config.PUBLICATION_LAG_SEASONS]
        known_own = known[known.group == crop_index]
        if len(known_own) < config.MIN_TRAIN_SEASONS:
            continue
        prediction = _predict(name, known, np.log(row.area_ratio), crop_index)
        if name == "logistic crash":
            actual, baseline = float(row.crash), known_own.crash.mean()
        else:
            actual, baseline = np.log(row.price_ratio), np.log(known_own.price_ratio).mean()
        errors.append((prediction - actual) ** 2)
        base_errors.append((baseline - actual) ** 2)
    if not errors or not sum(base_errors):
        return None, len(errors)
    return float(1 - np.mean(errors) / np.mean(base_errors)), len(errors)


def _limit_ratio(name: str, crop: str) -> tuple[float | None, str]:
    """Area ratio at which the model reaches a crash, within observed areas."""
    data, own = _training_data(name, crop), history(crop)
    grid = np.linspace(np.log(own.area_ratio.min()), np.log(own.area_ratio.max()), 200)
    predictions = np.array([_predict(name, data, g, config.DCS_CROPS.index(crop)) for g in grid])
    if name == "logistic crash":
        rising, crashed = predictions[-1] > predictions[0], predictions >= config.CRASH_PROBABILITY_LIMIT
    else:
        rising, crashed = predictions[-1] < predictions[0], predictions <= np.log(config.CRASH_RATIO)
    if not rising:
        return None, "more area did not mean lower prices"
    if not crashed.any() or crashed[0]:
        return None, "no crash level inside the observed areas"
    return float(np.exp(grid[crashed.argmax()])), "ok"


@lru_cache(maxsize=None)
def compare(crop: str) -> tuple[dict, ...]:
    results = []
    for name in MODELS:
        skill, tests = _skill(name, crop)
        ratio, reason = _limit_ratio(name, crop)
        if skill is None or skill < config.MIN_SKILL:
            reason = "not clearly better than ignoring area" + ("" if reason == "ok" else f"; {reason}")
        usable = reason == "ok"
        results.append({"model": name, "skill": skill, "test_seasons": tests, "usable": usable,
                        "limit_ratio": ratio if usable else None, "reason": reason})
    return tuple(results)


def select(crop: str) -> dict | None:
    """The most skilful usable model, or None."""
    usable = [m for m in compare(crop) if m["usable"]]
    return max(usable, key=lambda m: m["skill"]) if usable else None
