"""Can a price crash at harvest be predicted from prices known at planting time?

Walk-forward test: each season is predicted by a model trained only on seasons
whose harvest had finished before the planting decision. Settings are fixed in
advance, not tuned on the results.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crowdrec import config, data  # noqa: E402

LEAD_WEEKS = 13  # planting decision this long before the harvest window (assumption)
MIN_TRAIN = 20
warnings.filterwarnings("ignore", category=FutureWarning)
FEATURES = ["level", "momentum", "last_same_season", "volatility", "yala"]


def table() -> pd.DataFrame:
    rows = []
    for crop in config.CROPS:
        series = data.prices()[crop]
        for year in range(2017, 2026):
            for season, (first, last) in config.HARVEST_WEEKS.items():
                harvest, prior = data.harvest_median(crop, season, year), data.prior_median(crop, season, year)
                decision = year * 52 + first - 1 - LEAD_WEEKS
                known = series.loc[: decision - 1]
                year_known, recent, before = known.loc[decision - 52 :], known.loc[decision - 8 :], known.loc[decision - 16 : decision - 9]
                previous, previous_prior = data.harvest_median(crop, season, year - 1), data.prior_median(crop, season, year - 1)
                if not (harvest and prior and previous and previous_prior) or len(year_known) < 30 or len(recent) < 4 or len(before) < 4:
                    continue
                rows.append({
                    "crop": crop, "season": season, "year": year,
                    "decision": decision, "end": year * 52 + last - 1,
                    "level": np.log(recent.median() / year_known.median()),
                    "momentum": np.log(recent.median() / before.median()),
                    "last_same_season": np.log(previous / previous_prior),
                    "volatility": float(np.log(year_known).diff().std()),
                    "yala": float(season == "Yala"),
                    "crash": int(harvest / prior < config.CRASH_RATIO),
                })
    return pd.DataFrame(rows).sort_values("decision").reset_index(drop=True)


def models():
    return {
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(C=0.5)),
        "random forest": RandomForestClassifier(n_estimators=500, max_depth=3, min_samples_leaf=3, random_state=0),
    }


def main() -> None:
    frame = table()
    tests, predictions = [], {name: [] for name in ["crash rate (baseline)", *models()]}
    for i, row in frame.iterrows():
        train = frame[frame.end < row.decision]
        if len(train) < MIN_TRAIN or train.crash.nunique() < 2:
            continue
        tests.append(i)
        predictions["crash rate (baseline)"].append(train.crash.mean())
        for name, model in models().items():
            model.fit(train[FEATURES], train.crash)
            predictions[name].append(model.predict_proba(frame.loc[[i], FEATURES])[0, 1])
    test = frame.loc[tests]
    y = test.crash.to_numpy()
    print(f"{len(frame)} crop-seasons, {frame.crash.sum()} crashes. Tested {len(y)} ({y.sum()} crashes), {test.year.min()}-{test.year.max()}.\n")
    base = np.array(predictions["crash rate (baseline)"])
    rng = np.random.default_rng(0)
    seasons = (test.year.astype(str) + test.season).to_numpy()
    groups = [np.flatnonzero(seasons == s) for s in np.unique(seasons)]
    print(f"{'model':<24}{'skill':>7}{'95% range':>17}{'AUC':>6}  crashes caught / false alarms")
    for name, p in predictions.items():
        p = np.array(p)
        error, base_error = (p - y) ** 2, (base - y) ** 2
        skill = 1 - error.mean() / base_error.mean()
        samples = []
        for _ in range(2000):  # resample whole seasons: crops in one season move together
            picked = np.concatenate([groups[g] for g in rng.integers(len(groups), size=len(groups))])
            samples.append(1 - error[picked].mean() / base_error[picked].mean())
        low, high = np.percentile(samples, [2.5, 97.5])
        # Warn for the highest-risk seasons, as many as crashed in the training data on average.
        flagged = np.zeros(len(y), bool)
        flagged[np.argsort(-p, kind="stable")[: round(base.mean() * len(y))]] = True
        auc = roc_auc_score(y, p)
        warn = "-" if name.startswith("crash rate") else f"{int((flagged & (y == 1)).sum())} of {int(y.sum())} / {int((flagged & (y == 0)).sum())}"
        print(f"{name:<24}{skill:>7.2f}{f'{low:.2f} to {high:.2f}':>17}{auc:>6.2f}  {warn}")


if __name__ == "__main__":
    main()
