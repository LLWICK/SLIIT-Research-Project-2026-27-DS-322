# Research Logbook – Member 3

| | |
|---|---|
| **Name** | Senaratna S.T.S |
| **Registration No.** | IT23205260 |
| **Project ID** | J26-DS-322 |
| **Role** | Member 3 – Market Saturation & Recommendation Engine (MSRS / DCVS) |
| **Period** | 22 September 2026 – 19 October 2026 |

---

## Week 1 (22 Sep – 28 Sep)

| Date | Title | Task done |
|---|---|---|
| 22 Sep 2026 (Tue) | Review of initial MSRS/DCVS engine | Reviewed the first version of the MSRS/DCVS calculation engine and Streamlit dashboard. Listed its limitations (hard-coded inputs, no persistence of commitments, no API) and defined the scope for the next prototype version. |
| 24 Sep 2026 (Thu) | HARTI price data analysis (Part 1) | Loaded the HARTI weekly wholesale vegetable price dataset (17,000+ records). Cleaned crop and market names, handled missing weeks and converted prices to a consistent LKR/kg format. |
| 25 Sep 2026 (Fri) | HARTI price data analysis (Part 2) | Analysed seasonal price patterns for carrot, leeks and tomato across Dambulla, Colombo, Meegoda and Nuwara Eliya. Identified historical price crash periods to use later for weight calibration and validation. |
| 27 Sep 2026 (Sun) | MSRS formula refinement | Redefined MSRS as a bounded 0–1 score: 0 below 80 % of market capacity, linear increase, and 1 at 120 % of capacity. Defined Low / Moderate / High risk tiers and added a demo `reference_capacity_ha` placeholder per crop. |

## Week 2 (29 Sep – 5 Oct)

| Date | Title | Task done |
|---|---|---|
| 30 Sep 2026 (Wed) | Domain model design (Part 1) | Designed the core domain objects: crops, planting districts, markets, seasons (Maha / Yala), farmer requests and commitments. Wrote the configuration module for weights, thresholds and demo capacities. |
| 1 Oct 2026 (Thu) | Domain model design (Part 2) | Implemented bounded DCVS scoring, DCVS = 100 × (0.34·Price + 0.33·Suitability + 0.33·(1 − MSRS)), with input validation so DCVS always stays in 0–100 %. Wrote unit tests for MSRS, DCVS and risk tiers. |
| 3 Oct 2026 (Sat) | Forecast adapter for Member 2 output | Built the forecast adapter that reads Member 2 price forecasts (expected, lower and upper price per crop, market and horizon) from JSON and normalises them into a price attractiveness score for DCVS. |

## Week 3 (6 Oct – 12 Oct)

| Date | Title | Task done |
|---|---|---|
| 6 Oct 2026 (Tue) | Agro-climatic suitability mapping (Part 1) | Collected agro-climatic parameters (elevation, temperature, rainfall, soil type) for the 5 planting districts and the crop requirements for carrot, leeks and tomato. |
| 7 Oct 2026 (Wed) | Agro-climatic suitability mapping (Part 2) | Implemented the suitability module that maps district parameters against crop requirements to produce a 0–1 suitability score. Added unit tests for suitability calculation. |
| 9 Oct 2026 (Fri) | Recommendation approaches study | Studied alternative recommendation approaches for crowding: TOPSIS (MCDM), BPR congestion curves, Markowitz portfolio land-splitting and Softmax load balancing. Prepared design notes on how each one uses MSRS and forecast uncertainty. |
| 11 Oct 2026 (Sun) | Weight calibration methods study | Studied data-driven weighting methods – Supervised Profit (learning to rank), Shannon Entropy, CRITIC and Cobweb policy simulation – and planned how to apply them to the HARTI price data to calibrate DCVS weights. |

## Week 4 (13 Oct – 19 Oct)

| Date | Title | Task done |
|---|---|---|
| 14 Oct 2026 (Wed) | Commitment store and service layer (Part 1) | Designed the SQLite schema for confirmed commitments (farmer, crop, district, market, season, hectares). Implemented the repository for creating and reading commitments. |
| 15 Oct 2026 (Thu) | Commitment store and service layer (Part 2) | Implemented idempotent update and cancel of commitments. Built the service layer that aggregates committed hectares and recalculates MSRS and DCVS whenever a commitment changes. |
| 18 Oct 2026 (Sun) | REST API and prototype integration | Built FastAPI endpoints, keeping `POST /recommendations/assess` separate from `POST /commitments`. Connected the API to the database and the Streamlit UI. Added `.gitignore` for system files and member data, then committed the crowding-aware crop recommendation prototype. |
| 19 Oct 2026 (Mon) | Multi-paradigm approaches and weight trainer | Implemented TOPSIS, BPR similarity, portfolio land-splitting and Softmax load balancing next to baseline DCVS, with automated suitability mapping. Added the data-driven weight trainer (Supervised Profit, Entropy, CRITIC, Cobweb, BPR α/β fitting) with API endpoints, a UI tab and test suites. |
