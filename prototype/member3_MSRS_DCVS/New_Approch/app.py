"""Streamlit app. Run from this folder: streamlit run app.py"""

from datetime import date

import pandas as pd
import streamlit as st

from crowdrec import config, data, forecasts, model, simulate, store, threshold

st.set_page_config(page_title="Crowd-aware crop recommender", layout="wide")
st.title("Crowd-aware crop recommender")
st.caption("Research prototype. Scores are not probabilities and do not predict price crashes.")

left, middle, right = st.columns(3)
season = left.selectbox("Season", list(config.HARVEST_WEEKS))
year = int(middle.number_input("Harvest year", min_value=2027, max_value=2035, value=2027))
districts = sorted(d for d in data.extent("leeks").columns if d != "National Total")
district = right.selectbox("District", districts, index=districts.index("Nuwara Eliya"))

farmer_tab, expert_tab, sim_tab, model_tab = st.tabs(
    ["Recommendation", "Agriculture expert", "Simulation", "Threshold models"]
)

with expert_tab:
    st.write(f"National area planted so far, {season} {year}. All crops start at 0 ha.")
    st.caption(
        "Leave out commitments made in this app. Where the limit is a DoA target, enter DoA figures: "
        "DoA and DCS areas differ and must not be mixed."
    )
    saved = store.reports(season, year)
    with st.form("planted"):
        as_of = st.date_input("Figures are as of", value=date.today())
        entries = {}
        for crop in config.CROPS:
            limit = model.limit_for(crop, season, year)
            help_text = f"Limit: {limit['hectares']:.0f} ha ({limit['basis']})" if limit else "No limit available"
            entries[crop] = st.number_input(
                f"{crop.title()} (ha)", min_value=0.0, value=float(saved[crop][0]), step=10.0, key=f"{crop}-{season}-{year}"
            )
            st.caption(help_text)
        if st.form_submit_button("Save"):
            for crop, hectares in entries.items():
                store.set_report(crop, season, year, hectares, as_of)
            st.success("Saved.")

with farmer_tab:
    proposed = st.number_input("Area you plan to plant (ha)", min_value=0.1, value=1.0, step=0.5)
    source = st.radio("Price basis", ["Component 2 forecast", "Placeholder (last observed harvest)"], horizontal=True)
    horizon = None
    if source.startswith("Component"):
        horizon = st.selectbox("Forecast horizon (weeks)", forecasts.horizons(), index=len(forecasts.horizons()) - 1)
        st.warning(
            "These forecasts were issued in September 2025. They do not cover the "
            f"{season} {year} harvest, so use them for demonstration only."
        )

    reports, committed = store.reports(season, year), store.committed(season, year)
    result = model.recommend(district, season, year, proposed, reports, committed, horizon)
    ranked = result["ranked"]
    if not ranked:
        st.warning("No crop can be scored for this district and season.")
    else:
        st.subheader(f"Recommended: {ranked[0]['crop'].title()}")
        st.caption("Crops with room under their limit come first, best score first.")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Crop": r["crop"].title(),
                        "Score (50 = normal)": r["score"],
                        "Score ignoring crowding": r["score_without_crowding"],
                        "Expected total (ha)": r["expected_total_ha"],
                        "Limit (ha)": r["limit_ha"],
                        "Headroom (ha)": r["headroom_ha"],
                        "Forecast (Rs/kg)": r["forecast_price"],
                        "Normal (Rs/kg)": r["normal_price"],
                    }
                    for r in ranked
                ]
            ),
            hide_index=True,
        )
        for r in ranked:
            name = r["crop"].title()
            if r["share_of_limit"] > 1:
                st.error(f"{name}: with your area, planting reaches {r['share_of_limit']:.0%} of the limit.")
            interval = f" (range {r['forecast_range'][0]:.0f} to {r['forecast_range'][1]:.0f})" if r["forecast_range"] else ""
            st.caption(
                f"**{name}**: limit: {r['limit_basis']}. Expected total: {r['total_basis']}. "
                f"Price: {r['forecast_source']}{interval}."
            )

        st.divider()
        st.subheader("Confirm a planting commitment")
        st.caption("Demonstration entries are simulated, not real farmer decisions.")
        with st.form("commit", clear_on_submit=True):
            farmer = st.text_input("Farmer reference", value="demo-farmer")
            crop = st.selectbox("Crop", [r["crop"] for r in ranked], format_func=str.title)
            if st.form_submit_button(f"Confirm {proposed:g} ha"):
                if farmer.strip():
                    store.add_commitment(farmer.strip(), district, crop, season, year, proposed)
                    st.rerun()
                st.error("Enter a farmer reference.")

    existing = store.commitments(season, year)
    if existing:
        st.write(f"Confirmed commitments, {season} {year}")
        st.dataframe(pd.DataFrame(existing)[["id", "farmer", "district", "crop", "hectares"]], hide_index=True)
        chosen = st.selectbox("Commitment to cancel", [c["id"] for c in existing])
        if st.button("Cancel commitment"):
            store.cancel_commitment(chosen)
            st.rerun()
    for crop, reason in result["excluded"].items():
        st.caption(f"Not ranked: {crop.title()} ({reason}).")

with model_tab:
    st.write(
        "Each model is tested on seasons later than those it learned from. Skill above 0 beats ignoring area; "
        f"at least {config.MIN_SKILL:.2f} is needed to set a limit."
    )
    for crop in config.DCS_CROPS:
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

with sim_tab:
    st.write(
        f"Simulated farmers, {season} {year}. Compares planting above the limits when a share of land follows "
        "each strategy. These are not real farmer decisions, and prices and crashes are not simulated."
    )
    basis = st.radio("Prices used", ["Component 2 forecast", "Placeholder"], horizontal=True, key="sim_basis")
    demand = st.slider("Land seeking a crop, as a multiple of the limits", 0.5, 1.5, config.SIM_DEMAND, 0.1)
    sees_all = st.checkbox("Expert reports let the system see farmers who do not use it", value=True)
    if st.button("Run simulation"):
        horizon_used = max(forecasts.horizons()) if basis.startswith("Component") else None
        with st.spinner("Simulating..."):
            table = simulate.compare(season, year, horizon_used, demand, sees_all=sees_all)
        for others in simulate.OTHERS:
            st.markdown(f"**Planting above limits (%), when non-adopters plant {others}**")
            wide = table[table.others == others].pivot_table(index="adoption", columns="strategy", values="excess_pct")
            wide.index = [f"{a:.0%} adoption" for a in wide.index]
            st.line_chart(wide[simulate.STRATEGIES], x_label="Adoption", y_label="% above limits")
            st.dataframe(wide[simulate.STRATEGIES].round(1))
