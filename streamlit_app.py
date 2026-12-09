import streamlit as st
import joblib
import pandas as pd
import plotly.graph_objects as go

st.set_page_config(page_title="TariffTwin Simulator", layout="wide")
st.title("TariffTwin: India Palm Oil Tariff & Volatility Simulator")

@st.cache_resource
def load_engine():
    return joblib.load("TariffTwin_LightGBM_Engine.joblib")

bundle = load_engine()
scaler, models, feature_cols, base_window = (
    bundle["scaler"], bundle["models"], bundle["feature_cols"], bundle["baseline_window"]
)

col1, col2, col3, col4 = st.columns(4)
tariff_pct = col1.slider("Import Tariff Rate (%)", 0.0, 35.0, 15.0, 2.5)
price_shock = col2.slider("Global CPO Price Shock (%)", -25.0, 35.0, 0.0, 5.0)
fx_shock = col3.slider("USD/INR Shock (%)", -5.0, 15.0, 0.0, 2.5)
inf_delta = col4.slider("CPI Inflation Shift (pp)", -2.0, 4.0, 0.0, 0.5)

target_tariff = tariff_pct / 100.0
scen = base_window.copy()
scen["tariff_rate"] = scen["lag_tariff_1"] = scen["lag_tariff_7"] = target_tariff
scen["tariff_delta"] = target_tariff - base_window["tariff_rate"].iloc[0]
scen["world_price_usd"] *= (1.0 + price_shock / 100.0)
scen["usd_inr"] *= (1.0 + fx_shock / 100.0)
scen["inflation_rate"] += inf_delta
scen["cif_inr_mt"] = scen["world_price_usd"] * scen["usd_inr"]
scen["inflation_adj_import_cost"] = (scen["cif_inr_mt"] * (1.0 + target_tariff)) / (1.0 + scen["inflation_rate"] / 100.0)
scen["tariff_x_world_price"] = target_tariff * scen["world_price_usd"]
scen["tariff_x_fx"] = target_tariff * scen["usd_inr"]

X_base = scaler.transform(base_window[feature_cols])
X_scen = scaler.transform(scen[feature_cols])

metrics = {}
for t in ["import_volume_mt", "retail_price_inr_kg", "farmer_income_index", "govt_tariff_revenue_cr"]:
    b, s = float(models[t].predict(X_base).mean()), float(models[t].predict(X_scen).mean())
    metrics[t] = (b, s, ((s - b) / abs(b)) * 100.0)

b_risk = float(models["market_risk"].predict_proba(X_base)[:, 1].mean() * 100.0)
s_risk = float(models["market_risk"].predict_proba(X_scen)[:, 1].mean() * 100.0)

c_left, c_right = st.columns([1.2, 1])
with c_left:
    st.subheader("Comparative Policy Impact Assessment")
    st.dataframe(pd.DataFrame([
        ["Import Demand (MT/period)", f"{metrics['import_volume_mt'][0]:,.0f}", f"{metrics['import_volume_mt'][1]:,.0f}", f"{metrics['import_volume_mt'][2]:+.2f}%"],
        ["Retail Price (INR/kg)", f"₹{metrics['retail_price_inr_kg'][0]:.2f}", f"₹{metrics['retail_price_inr_kg'][1]:.2f}", f"{metrics['retail_price_inr_kg'][2]:+.2f}%"],
        ["Farmer Income Index", f"{metrics['farmer_income_index'][0]:.2f}", f"{metrics['farmer_income_index'][1]:.2f}", f"{metrics['farmer_income_index'][2]:+.2f}%"],
        ["Govt Tariff Revenue (INR Cr)", f"₹{metrics['govt_tariff_revenue_cr'][0]:.2f}", f"₹{metrics['govt_tariff_revenue_cr'][1]:.2f}", f"{metrics['govt_tariff_revenue_cr'][2]:+.2f}%"],
        ["High Market Risk Prob.", f"{b_risk:.1f}%", f"{s_risk:.1f}%", f"{s_risk - b_risk:+.1f} pp"]
    ], columns=["Indicator", "Baseline (5%)", "Simulated", "Net Shift"]), use_container_width=True)

with c_right:
    fig = go.Figure(go.Bar(
        x=["Import Volume", "Retail Price", "Farmer Income", "Govt Revenue"],
        y=[metrics[k][2] for k in ["import_volume_mt", "retail_price_inr_kg", "farmer_income_index", "govt_tariff_revenue_cr"]],
        marker_color=["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    ))
    fig.update_layout(title="Policy Trade-Off (% Shift)", yaxis_title="% Change", height=350)
    st.plotly_chart(fig, use_container_width=True)
