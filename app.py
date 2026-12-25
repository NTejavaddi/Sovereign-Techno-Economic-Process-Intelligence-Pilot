import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from src.engine import generate_plant_data, train_surrogate_models


st.set_page_config(page_title="Techno-Economic Reactor Pilot", layout="wide")
st.title("🏭 Techno-Economic Process & Margin Optimizer")
st.caption("End-to-End Pilot: Coupling Chemical Reactor Kinetics with Real-Time Market Economics")

@st.cache_resource
def load_pipeline():
    df = generate_plant_data(1200)
    y_mod, m_mod = train_surrogate_models(df)
    return df, y_mod, m_mod

df, yield_model, margin_model = load_pipeline()

# Sidebar Interactive Controls
st.sidebar.header("🎛️ Operating & Market Parameters")
temp = st.sidebar.slider("Reactor Temperature (°C)", 320, 460, 405)
pressure = st.sidebar.slider("Operating Pressure (bar)", 15, 45, 30)
purity = st.sidebar.slider("Feedstock Purity", 0.85, 0.99, 0.94)
energy = st.sidebar.slider("Energy Cost ($/MWh)", 45, 110, 70)
price = st.sidebar.slider("Product Market Price ($/ton)", 850, 1350, 1100)

input_row = pd.DataFrame([[temp, pressure, purity, energy, price]],
                         columns=["temp_c", "pressure_bar", "feed_purity", "energy_cost", "product_price"])

pred_yield = yield_model.predict(input_row)[0]
pred_margin = margin_model.predict(input_row)[0]

# Top KPI Cards
col1, col2, col3 = st.columns(3)
col1.metric("Predicted Conversion Yield", f"{pred_yield:.2f} %")
col2.metric("Hourly Net Economic Margin", f"${pred_margin:,.2f} / hr")
col3.metric("Annualized Run-Rate Profit", f"${pred_margin * 8000:,.0f} / yr")

# Temperature Sensitivity Curve under Current Market Prices
temps = np.linspace(320, 460, 60)
sweep_df = pd.DataFrame({
    "temp_c": temps, "pressure_bar": pressure, "feed_purity": purity,
    "energy_cost": energy, "product_price": price
})
sweep_df["Predicted Margin ($/hr)"] = margin_model.predict(sweep_df)

fig = px.line(sweep_df, x="temp_c", y="Predicted Margin ($/hr)",
              title="Real-Time Economic Sensitivity Across Reactor Temperatures")
fig.add_vline(x=temp, line_dash="dash", line_color="red", annotation_text="Current Setpoint")
st.plotly_chart(fig, use_container_width=True)

