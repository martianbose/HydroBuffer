import streamlit as st
from src.benchmark import generate_scenario_series, run_policy

st.set_page_config(page_title="HydroBuffer Telemetry", layout="wide")
st.title("HydroBuffer - Smart Irrigation & Flood Runoff Mitigation")
regime = st.selectbox("Weather Regime", ["dry_spell", "moderate_rain", "extreme_storm"], index=2)
policy = st.selectbox("Control Policy", ["predictive", "reactive", "fixed"], index=0)
hours = st.slider("Simulation Window (hours)", min_value=24, max_value=240, value=168, step=24)
sim_df = run_policy(generate_scenario_series(regime, hours, 42), policy)
c1, c2, c3 = st.columns(3)
c1.metric("Peak Surface Runoff (mm)", f"{sim_df['runoff_mm'].max():.2f}")
c2.metric("Total Irrigation (mm)", f"{sim_df['irrigation_mm'].sum():.2f}")
c3.metric("Crop Stress Hours", int(sim_df["crop_stress"].sum()))
st.line_chart(sim_df.set_index("hour")[["moisture_mm", "buffer_mm", "runoff_mm"]])
st.dataframe(sim_df.head(48), use_container_width=True)
