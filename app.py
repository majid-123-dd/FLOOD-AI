import streamlit as st
import joblib
import numpy as np
from PIL import Image
import base64

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Flood Risk AI Dashboard",
    layout="wide"
)

# -----------------------------
# Background Image Function
# -----------------------------
def set_background(image_file):
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    css = f"""
    <style>
    .stApp {{
        background-image: url("data:image/jpg;base64,{encoded}");
        background-size: cover;
        background-attachment: fixed;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

set_background("images/background.jpg")

# -----------------------------
# Load Model and Scaler
# -----------------------------
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

# -----------------------------
# Header
# -----------------------------
st.title("🌊 Tanzania Flood Risk Monitoring System")
st.markdown("### AI-Based Climate Risk Prediction Dashboard")
st.image("images/flood_banner.jpg", use_container_width=True)

# -----------------------------
# Region Selector
# -----------------------------
region = st.selectbox(
    "Select Region",
    ["Dar es Salaam", "Morogoro", "Mwanza", "Arusha", "Dodoma"]
)
st.write(f"📍 Monitoring Region: **{region}**")

# -----------------------------
# Input Section
# -----------------------------
st.markdown("## Enter Environmental Data")
col1, col2 = st.columns(2)

with col1:
    rainfall = st.slider("Rainfall (mm)", 0, 300, 120)
    river = st.slider("River Level (m)", 1, 10, 5)
    soil = st.slider("Soil Saturation (%)", 20, 100, 60)

with col2:
    elevation = st.slider("Elevation (m)", 0, 500, 150)
    drainage = st.slider("Drainage Quality (1-10)", 1, 10, 5)

# -----------------------------
# Prediction Button
# -----------------------------
if st.button("🚨 Predict Flood Risk"):

    input_data = np.array([[rainfall, river, soil, elevation, drainage]])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]

    st.markdown("## 📊 Prediction Result")
    st.metric("Flood Risk Score", f"{prediction:.2f}")

    # Risk Level Images
    if prediction > 250:
        st.error("⚠ HIGH FLOOD RISK")
        st.image("images/high.jpg", use_container_width=True)

    elif prediction > 150:
        st.warning("⚠ MEDIUM FLOOD RISK")
        st.image("images/medium.jpg", use_container_width=True)

    else:
        st.success("SAFE: LOW FLOOD RISK")
        st.image("images/low.jpg", use_container_width=True)

# -----------------------------
# Feature Importance Section
# -----------------------------
st.markdown("---")
st.markdown("## 📈 Model Insight")

try:
    importances = model.feature_importances_
    features = ["Rainfall", "River Level", "Soil Saturation", "Elevation", "Drainage"]
    st.bar_chart(dict(zip(features, importances)))
except:
    st.write("Feature importance not available for this model.")

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.markdown("Developed for Machine Learning Project (TEST 2)")
st.markdown("Climate Intelligence | Tanzania")
