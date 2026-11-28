"""Streamlit entry point."""

import streamlit as st

from src.dashboard import render_page
from src.demo_data import ensure_sample_files

st.set_page_config(
    page_title="Smart Inventory Intelligence",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

ensure_sample_files()
navigation = st.navigation(
    [
        st.Page(
            lambda: render_page("Executive Dashboard"),
            title="Executive Dashboard",
            default=True,
        ),
        st.Page("pages/1_Product_Management.py", title="Product Management"),
        st.Page("pages/2_Inventory_Overview.py", title="Inventory Overview"),
        st.Page("pages/3_Demand_Forecasting.py", title="Demand Forecasting"),
        st.Page("pages/4_ML_Model_Performance.py", title="ML Model Performance"),
        st.Page("pages/5_Inventory_Optimization.py", title="Inventory Optimization"),
        st.Page("pages/6_Stock_Alerts.py", title="Stock Alerts"),
        st.Page("pages/7_ABC_Analysis.py", title="ABC Analysis"),
        st.Page("pages/8_Sales_Analytics.py", title="Sales Analytics"),
        st.Page("pages/9_Reports_Exports.py", title="Reports & Exports"),
        st.Page("pages/10_Data_Upload.py", title="Data Upload"),
        st.Page("pages/11_Settings.py", title="Settings"),
        st.Page("pages/12_Advanced_Analytics.py", title="Advanced Analytics"),
        st.Page("pages/13_What_If_Simulation.py", title="What-if Simulation"),
        st.Page("pages/14_AI_Inventory_Assistant.py", title="AI Inventory Assistant"),
    ]
)
navigation.run()
