"""
Check whether a crash threshold in planted area is visible in the data.

Inputs : DCS workbook (Vegetable_extent_production_1.xlsx), HARTI weekly prices CSV
Output : season_panel.csv  (crop, season, year, extent, production,
                            rel_price, area_ratio, prod_ratio, crash)

Definitions (all PROPOSED, to be tested in sensitivity analysis):
- Price: weekly wholesale, geometric mean across HARTI markets.
- Harvest window (ASSUMPTION): Maha Y -> weeks 1-13 of Y; Yala Y -> weeks 27-43 of Y.
  DCS "Maha Y" is taken to mean the 2025/26-style season harvested in year Y.
- rel_price: median price in harvest window / median of the 52 weeks before it.
  Relative prices remove most of the 2022-23 inflation effect.
- area_ratio: season extent / mean extent of the previous 3 same-season values.
- crash: rel_price < 0.70.
Usage: python crash_threshold_check.py <dcs.xlsx> <harti.csv>
"""
import sys
import numpy as np
import pandas as pd

CRASH_RATIO = 0.70
WINDOWS = {"Maha": (1, 13), "Yala": (27, 43)}
CROP_MAP = {"Tomatoes": "tomato", "Leeks": "leeks"}  # crops present in both sources


def load_dcs(path):
    rows = []
    for sheet, df in pd.read_excel(path, sheet_name=None, header=None).items():
        if sheet not in CROP_MAP:
            continue
        years = df.iloc[2, 1:].ffill()
        meas = df.iloc[3, 1:].ffill()
        seas = df.iloc[4, 1:]
        nat = df.index[df.iloc[:, 0] == "National Total"][0]
        for j in range(1, df.shape[1]):
            if seas.iloc[j - 1] in WINDOWS:
                rows.append((CROP_MAP[sheet], seas.iloc[j - 1], int(years.iloc[j - 1]),
                             meas.iloc[j - 1], df.iloc[nat, j]))
    d = pd.DataFrame(rows, columns=["crop", "season", "year", "measure", "value"])
    d["value"] = pd.to_numeric(d.value.astype(str).str.replace(",", ""), errors="coerce")
    d = d.pivot_table(index=["crop", "season", "year"], columns="measure", values="value").reset_index()
    d = d.rename(columns={"Extent": "extent", "Production": "production"}).sort_values(["crop", "season", "year"])
    grp = d.groupby(["crop", "season"])
    d["area_ratio"] = d.extent / grp.extent.transform(lambda s: s.shift(1).rolling(3, min_periods=2).mean())
    d["prod_ratio"] = d.production / grp.production.transform(lambda s: s.shift(1).rolling(3, min_periods=2).mean())
    return d


def load_prices(path):
    p = pd.read_csv(path)
    p = p[(p.price_type == "wholesale") & (~p.is_missing)]
    w = (p.groupby(["crop_code", "year", "week"]).price
           .apply(lambda s: np.exp(np.log(s).mean())).reset_index())
    w["idx"] = (w.year - w.year.min()) * 52 + w.week - 1
    return w, w.year.min()


def main(dcs_path, price_path):
    d = load_dcs(dcs_path)
    w, y0 = load_prices(price_path)
    rel = []
    for _, r in d.iterrows():
        a, b = WINDOWS[r.season]
        s, e = (r.year - y0) * 52 + a - 1, (r.year - y0) * 52 + b - 1
        g = w[w.crop_code == r.crop]
        win, pre = g[(g.idx >= s) & (g.idx <= e)].price, g[(g.idx >= s - 52) & (g.idx < s)].price
        rel.append(win.median() / pre.median() if len(win) >= 8 and len(pre) >= 40 else np.nan)
    d["rel_price"] = rel
    d = d.dropna(subset=["rel_price", "area_ratio"])
    d["crash"] = d.rel_price < CRASH_RATIO
    d.round(3).to_csv("season_panel.csv", index=False)

    for crop, g in d.groupby("crop"):
        r_area = np.corrcoef(np.log(g.area_ratio), np.log(g.rel_price))[0, 1]
        print(f"{crop}: {len(g)} seasons, {g.crash.sum()} crashes, "
              f"corr(log area_ratio, log rel_price) = {r_area:.2f}")
        print("  median area_ratio  crash:", round(g[g.crash].area_ratio.median(), 2),
              " no crash:", round(g[~g.crash].area_ratio.median(), 2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
