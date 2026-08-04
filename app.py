import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Set Page Config
st.set_page_config(
    page_title="Rainfall Prediction Intelligence System",
    page_icon="🌧️",
    layout="wide"
)

# Custom Styling
st.markdown("""
    <style>
    .main-header { font-size: 2.2rem; font-weight: bold; color: #1E3A8A; text-align: center; margin-bottom: 20px; }
    .stButton>button { background-color: #2563EB; color: white; font-weight: bold; border-radius: 8px; height: 3em; width: 100%; }
    .metric-card { background-color: #F3F4F6; padding: 15px; border-radius: 10px; border-left: 5px solid #2563EB; }
    </style>
""", unsafe_allow_html=True)

st.markdown("<div class='main-header'>🌧️ Computational Intelligence Rainfall Predictor</div>", unsafe_allow_html=True)
st.write("Enter atmospheric observations below to generate a real-time rainfall probability assessment.")

# Load Saved Model Artifact
@st.cache_resource
def load_model():
    data = joblib.load("model_artifacts/final_rainfall_model.pkl")
    return data['model'], data['features']

try:
    model, feature_names = load_model()
    st.sidebar.success("✅ Model Artifact Loaded Successfully")
except Exception as e:
    st.error(f"Error loading model artifact: {e}")
    st.stop()

# Input Layout (Two Columns)
col1, col2 = st.columns(2)

with col1:
    st.subheader("🌡️ Temperature & Pressure")
    temparature = st.number_input("Current Temperature (°C)", value=25.0, step=0.1)
    maxtemp = st.number_input("Maximum Temperature (°C)", value=30.0, step=0.1)
    mintemp = st.number_input("Minimum Temperature (°C)", value=20.0, step=0.1)
    dewpoint = st.number_input("Dewpoint (°C)", value=22.0, step=0.1)
    pressure = st.number_input("Atmospheric Pressure (hPa)", value=1012.0, step=0.5)

with col2:
    st.subheader("💨 Atmospheric Conditions")
    humidity = st.slider("Humidity (%)", min_value=0.0, max_value=100.0, value=85.0)
    cloud = st.slider("Cloud Cover (%)", min_value=0.0, max_value=100.0, value=75.0)
    sunshine = st.number_input("Sunshine Hours", min_value=0.0, max_value=24.0, value=2.5, step=0.5)
    windspeed = st.number_input("Wind Speed (km/h)", min_value=0.0, value=15.0, step=1.0)
    winddirection = st.number_input("Wind Direction (degrees)", min_value=0.0, max_value=360.0, value=180.0, step=5.0)
    day = st.number_input("Day of Year (1-365)", min_value=1, max_value=365, value=180)

st.divider()

# Prediction Execution
if st.button("🔮 Calculate Rainfall Probability"):
    # Feature Engineering (Exact matching training logic)
    temp_range = maxtemp - mintemp
    dew_spread = temparature - dewpoint
    cloud_humidity_idx = (cloud / 100.0) * (humidity / 100.0)
    sunshine_cloud_ratio = sunshine / (cloud + 1.0)
    day_sin = np.sin(2 * np.pi * day / 365.0)
    day_cos = np.cos(2 * np.pi * day / 365.0)

    # Build input DataFrame
    input_data = pd.DataFrame([{
        'day': day,
        'pressure': pressure,
        'maxtemp': maxtemp,
        'temparature': temparature,
        'mintemp': mintemp,
        'dewpoint': dewpoint,
        'humidity': humidity,
        'cloud': cloud,
        'sunshine': sunshine,
        'winddirection': winddirection,
        'windspeed': windspeed,
        'temp_range': temp_range,
        'dew_spread': dew_spread,
        'cloud_humidity_idx': cloud_humidity_idx,
        'sunshine_cloud_ratio': sunshine_cloud_ratio,
        'day_sin': day_sin,
        'day_cos': day_cos
    }])[feature_names]

    # Model Inference
    prob_rain = model.predict_proba(input_data)[0][1]
    pct_rain = prob_rain * 100

    # Display Results
    res_col1, res_col2 = st.columns(2)

    with res_col1:
        st.metric(label="Predicted Probability of Rain", value=f"{pct_rain:.1f}%")
        st.progress(prob_rain)

    with res_col2:
        if pct_rain >= 60.0:
            st.error("🚨 HIGH RISK: High likelihood of precipitation!")
        elif pct_rain >= 35.0:
            st.warning("⚠️ MODERATE RISK: Rain possible, stay updated.")
        else:
            st.success("☀️ LOW RISK: Low likelihood of precipitation.")

    st.subheader("💡 Key Calculated Meteorological Metrics")
    st.json({
        "Dewpoint Depression (°C)": round(dew_spread, 2),
        "Diurnal Temp Range (°C)": round(temp_range, 2),
        "Cloud-Humidity Index": round(cloud_humidity_idx, 3)
    })