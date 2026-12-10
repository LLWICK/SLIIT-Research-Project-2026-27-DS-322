# Crowd-aware crop recommender (MSRS / DCVS)

Final-year research project, SLIIT IT4010: "Data-Driven Decision Support System to Mitigate
the Cobweb Effect in Sri Lankan Vegetable Markets Using Multi-Source Predictive Analytics".
This repo is **Component 3 only** (my part): Market Saturation Risk Score (MSRS),
Dynamic Crop Viability Score (DCVS), dynamic crowding updates, crop recommendation engine,
historical validation, REST API.

Other components (owned by teammates, do NOT rebuild them here):
1. Data fusion + Data Reliability Index (DRI)
2. Price forecasting (ARIMA/SARIMA/XGBoost/LSTM), gives forecast price + interval
4. Multi-agent simulation (adoption 10/30/50/70%), consumes my scores

## Research rules (important)
- Every formula, weight, threshold and window below is **PROPOSED** until tested.
  Keep them as config values, never hard-code silently.
- Never invent data, columns, crash events or results. If data is insufficient, say so.
- Backtests must be decision-time aware: only use data *published* before the decision date
  (use `report_date`, not `as_of_date`; DCS seasonal figures appear months after the season).
- Simulated commitments must be labelled as simulated, never presented as real farmer decisions.
- Never treat missing values as zero. Return "insufficient data" instead of a confident score.
- Prefer simple, interpretable methods; small data (about 17 seasons per crop).

## Data (put files in data/raw/)
| File | What | Notes |
|---|---|---|
| `Vegetable_extent_production_1.xlsx` | DCS extent (ha) & production (t), by district, Yala/Maha, 2001-2026; sheets Tomatoes, Leeks, Cabbages, Big Onion | Wide format, 3 header rows (year / Extent-Production / Yala-Maha-Total). **No carrot yet.** Big Onion 2019 missing; Big Onion 2013 identical to 2012 (suspect). 2009 Yala missing for all crops. "Maha Y" appears to mean season harvested in Y (e.g. 2025/26 = 2026 Maha), still to confirm. Leeks yield unstable (15 to 48 t/ha). |
| `harti_price_weekly.csv` | HARTI weekly prices 2015-2025, carrot/leeks/tomato, retail+wholesale, markets colombo/meegoda/dambulla/nuwara_eliya | Wholesale starts 2016. About 7% weeks missing (`is_missing`). No Big Onion. Market name changes N'Eliya -> Nuwara Eliya. |
| `curated.cultivation_extent.loaded-rows.csv` | DoA monthly progress: cumulative planted ha vs target, by region | Gives within-season commitment curve. Few seasons (carrot 2021/22 Maha, 2024/25 Maha, 2026 Yala partial; leeks 2024/25 Maha, 2025 Yala full curve, 2026 Yala partial). Filter `region_level` (subtotals double count). Region names inconsistent (Baticaloa/Batticaloa). |
| `curated.cbsl_price_daily.loaded-rows.csv` | CBSL daily, Jan-Jul 2026, carrot/tomato, Pettah & Dambulla | `baseline_price` = previous day's price, not a reference price. |

Crops with both area and price: leeks, tomato. Key validation crops are Big Onion, carrot, leeks.
Nuwara Eliya + Badulla hold 94-98% of leeks/carrot area, so score saturation at **national market level**.

## Findings so far
- `scripts/crash_threshold_check.py`: seasonal national area ratio (vs previous 3 same seasons)
  does NOT separate crash seasons (harvest price < 0.7 x previous 52-week median) from others.
  Leeks 5 crashes / 17 seasons, tomato 3 / 17. Corr(area, price): leeks +0.30, tomato -0.21.
- Tomato shows lagged supply response: corr(previous season price, area ratio) = +0.39.
- 2025 Yala leeks: DCS area 730.6 ha vs DoA 1,557 ha (117% of target); season crashed.
  DoA figure fits the crowding hypothesis; source disagreement must be resolved.
- Harvest windows used (assumption): Maha weeks 1-13, Yala weeks 27-43.

## Planned recommendation design (v1, proposed)
For a (district, season) request, for each candidate crop:
1. **Suitability gate**: crop grown in the district in enough recent seasons (DCS); later add weather.
2. **Attractiveness** A = forecast harvest price / normal price (same-season median of last 3 years).
3. **Projected final area** = observed commitments / f(t) (DoA curve), blended with a supply-response
   prior early in the season; then pressure R = projected area / reference (DoA target or 3-season mean).
4. **Crash probability** p = logistic(a + b*log R [+ c*log previous price]), fitted on history;
   fallback heuristic must be labelled.
5. **Risk-adjusted price ratio** E = (1 - p) * A + p * C, where C = typical price ratio in crash seasons.
6. **DCVS** = 50 * E capped to 0-100 (50 = normal market). Not a probability.
7. **Confidence** shown separately (forecast interval width, DRI, data coverage).
8. **Headroom** = hectares left before p exceeds a set level; proposed commitments create soft
   reservations that expire; confirmed ones update totals; only the affected crop is recomputed.
9. Return top crops with scores, headroom and component-based explanations.

Baselines to beat: price-only ranking; price + suitability; static vs dynamic.

## Layout
- `data/raw/` original files (never edit), `data/processed/` tidy outputs
- `scripts/` one-off analysis; move reusable code into a package when stable
- Python, pandas; keep scripts runnable from the repo root
