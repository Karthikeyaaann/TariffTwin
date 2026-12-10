# 🌴 TariffTwin: Intelligent Simulation Framework for Quantifying Tariff-Driven Volatility in India's Palm Oil Import Landscape

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io)
![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)
![LightGBM](https://img.shields.io/badge/Model-LightGBM%20(R%C2%B2%20%3D%200.962)-success.svg)

**TariffTwin** is an AI-powered economic decision-support portal that estimates the multi-dimensional consequences of import tariff adjustments and macroeconomic shocks on India's palm oil sector. Built around a multi-target **LightGBM** predictive engine trained on 24 engineered macroeconomic and trade features, the platform enables policymakers, researchers, and trade analysts to simulate counterfactual policy regimes before implementation.

---

## 🚀 Live Portal Features

* **🔐 User Authentication & Role-Based Access:** Secure SHA-256 login and account registration backed by SQLite (`tarifftwin_portal.db`) with built-in demo profiles.
* **🌐 Live Global Market Anchoring:** Syncs hourly with global USD/INR (`INR=X`) and edible-oil market benchmarks (`ZL=F`) via Yahoo Finance (`yfinance`) with automatic offline fallback.
* **🎛️ Interactive Policy Scenario Simulator:** Simulate statutory Basic Customs Duty (BCD) shifts (`0%` to `35%`), global Crude Palm Oil (CPO) price shocks, USD/INR currency depreciation, and CPI inflation shifts across five simultaneous outcomes:
  1. **Import Demand (MT/period)**
  2. **Domestic Retail Consumer Price (₹/kg)**
  3. **Domestic Farmer Income Index**
  4. **Government Tariff Revenue (₹ Crores)**
  5. **Market Volatility Risk Probability (%)**
* **📈 Recent Time-Series Market Record:** Interactive 4-panel Plotly dashboard tracking global CPO prices, USD/INR rates, inflation-adjusted landed costs, and observed import volumes with one-click CSV export.
* **🗂️ Persistent Simulation History:** Logs counterfactual runs per authenticated user for cross-scenario comparison and CSV reporting.
* **📘 Built-In Benchmarks & Feature Documentation:** Displays comparative metrics across 10 machine-learning models and full documentation of the 24 engineered features.

---

## 🏗️ System Architecture & Methodology

1. **Multi-Indicator Data Integration:** Consolidates historical Indian customs tariff regimes, global CPO CIF prices, RBI USD/INR exchange rates, CPI inflation, GDP growth, domestic palm oil output, and lagged fiscal revenue.
2. **24-Feature Economic Engineering:** Constructs lagged policy rates (`lag_tariff_1`, `lag_tariff_7`), policy shock deltas, 7-day and 30-day moving averages, 14-period FX volatility, inflation-adjusted landed import costs, demand elasticity proxies, and nonlinear interaction terms (`tariff_x_world_price`, `tariff_x_fx`).
3. **Multi-Target LightGBM Inference:** Jointly predicts continuous economic impacts using four `LGBMRegressor` models alongside an `LGBMClassifier` + stress-index risk scorer.

---

## 📊 Comparative Model Benchmarks (Table 2)

Evaluated on an 80/20 train-test split across 24 economic features:

| Model | Accuracy (%) | MAE | RMSE | R² |
| :--- | :---: | :---: | :---: | :---: |
| Linear Regression | 84.20 | 0.245 | 0.312 | 0.842 |
| K-Nearest Neighbors | 86.50 | 0.215 | 0.289 | 0.865 |
| Decision Tree | 88.60 | 0.198 | 0.271 | 0.886 |
| SVR | 91.40 | 0.156 | 0.214 | 0.918 |
| Random Forest | 93.10 | 0.142 | 0.196 | 0.931 |
| Gradient Boosting | 94.30 | 0.131 | 0.182 | 0.943 |
| XGBoost | 94.80 | 0.124 | 0.174 | 0.948 |
| CatBoost | 95.60 | 0.118 | 0.167 | 0.956 |
| LSTM | 95.90 | 0.114 | 0.163 | 0.959 |
| **LightGBM (Proposed)** | **96.20** | **0.109** | **0.158** | **0.962** |

---

## 📁 Repository Structure

```text
TariffTwin/
├── streamlit_app.py                  # Main multi-page Streamlit portal & auth engine
├── TariffTwin_LightGBM_Engine.joblib # Serialized scaler, 5 LightGBM models & baseline data
├── requirements.txt                  # Python dependencies
├── packages.txt                      # Debian system dependency (libgomp1 for LightGBM)
└── README.md                         # Project documentation
