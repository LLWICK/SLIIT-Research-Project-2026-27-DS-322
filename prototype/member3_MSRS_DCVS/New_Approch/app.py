"""Streamlit app. Run from this folder: streamlit run app.py"""

import pandas as pd
import streamlit as st

from crowdrec import config, data, model, store, threshold

st.set_page_config(page_title="Crowd-aware crop recommender", layout="wide")
st.title("Crowd-aware crop recommender")
st.caption("Research prototype. Scores are not probabilities and do not predict price crashes.")

left, middle, right = st.columns(3)
season = left.selectbox("Season", list(config.HARVEST_WEEKS))
year = int(middle.number_input("Harvest year", min_value=2027, max_value=2035, value=2027))
districts = sorted(d for d in data.extent("leeks").columns if d != "National Total")
district = right.selectbox("District", districts, index=districts.index("Nuwara Eliya"))

farmer_tab, expert_tab, model_tab = st.tabs(["Recommendation", "Agriculture expert", "Threshold models"])

with expert_tab:
    st.write(f"National area planted so far, {season} {year}. All crops start at 0 ha.")
    saved = store.planted(season, year)
    with st.form("planted"):
        entries = {
            crop: st.number_input(
                f"{crop.title()} (ha)", min_value=0.0, value=float(saved[crop]), step=10.0, key=f"{crop}-{season}-{year}"
            )
            for crop in config.CROPS
        }
        if st.form_submit_button("Save"):
            for crop, hectares in entries.items():
                store.set_planted(crop, season, year, hectares)
            st.success("Saved.")

with farmer_tab:
    proposed = st.number_input("Area you plan to plant (ha)", min_value=0.1, value=1.0, step=0.5)
    forecasts = {}
    st.caption("Without entered forecasts a placeholder (last observed harvest price) is used, so the ranking says little.")
    with st.expander("Forecast harvest prices (optional, from the price forecasting component)"):
        for crop in config.CROPS:
            value = st.number_input(f"{crop.title()} forecast (Rs/kg, 0 = placeholder)", min_value=0.0, value=0.0)
            if value:
                forecasts[crop] = value

    result = model.recommend(district, season, year, proposed, store.planted(season, year), forecasts)
    if not result["ranked"]:
        st.warning("No crop can be scored for this district and season.")
    else:
        best = result["ranked"][0]
        st.subheader(f"Top ranked: {best['crop'].title()}")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Crop": item["crop"].title(),
                        "Score (50 = normal market)": item["score"],
                        "Score ignoring crowding": item["score_without_crowding"],
                        "Planted so far (ha)": item["current_ha"],
                        "Limit (ha)": item["limit_ha"],
                        "Headroom (ha)": item["headroom_ha"],
                        "Forecast (Rs/kg)": item["forecast_price"],
                        "Normal (Rs/kg)": item["normal_price"],
                    }
                    for item in result["ranked"]
                ]
            ),
            hide_index=True,
        )
        for item in result["ranked"]:
            name = item["crop"].title()
            if item["share_of_limit"] > 1:
                st.error(f"{name}: with your area, planting reaches {item['share_of_limit']:.0%} of the limit.")
            years = ", ".join(map(str, item["reference_years"]))
            st.caption(
                f"**{name}**: limit from {item['limit_basis']}, using {years}. "
                f"Forecast: {item['forecast_source']}. "
                f"History: {item['history_crashes']} crashes in {item['history_seasons']} seasons."
            )
        if any(item["limit_basis"].startswith("mean") for item in result["ranked"]):
            st.info(
                "Where no model passed its test, the limit is the average of recent seasons, used as a caution level. "
                "See the Threshold models tab."
            )
    for crop, reason in result["excluded"].items():
        st.caption(f"Not ranked: {crop.title()} ({reason}).")

with model_tab:
    st.write(
        "Each model is tested on seasons later than those it learned from. Skill above 0 beats ignoring area; "
        f"at least {config.MIN_SKILL:.2f} is needed to set a limit."
    )
    for crop in config.CROPS:
        st.subheader(crop.title())
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Model": m["model"],
                        "Skill": None if m["skill"] is None else round(m["skill"], 2),
                        "Seasons tested": m["test_seasons"],
                        "Sets the limit?": "yes" if m["usable"] else "no",
                        "Reason": m["reason"],
                    }
                    for m in threshold.compare(crop)
                ]
            ),
            hide_index=True,
        )
