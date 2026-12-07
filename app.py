from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st

# Load the trained model and feature configuration saved by the notebook.
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "crop_recommendation_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

st.set_page_config(page_title="Crop Recommendation System", page_icon="🌾", layout="centered")
st.title("🌾 Crop Recommendation System")
st.write(
    "Enter soil nutrient and weather measurements to predict a crop using "
    "the machine-learning model trained in the Jupyter Notebook."
)

if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    st.error("Trained model files are missing. Run the notebook first to train and save the model.")
    st.stop()

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)
    return model, metadata

model, metadata = load_model()

st.subheader("Enter input measurements")
st.caption("Use values and units consistent with the training dataset.")

with st.form("crop_prediction_form"):
    left, right = st.columns(2)
    with left:
        n = st.number_input("Nitrogen (N)", min_value=0.0, max_value=150.0, value=90.0)
        p = st.number_input("Phosphorus (P)", min_value=0.0, max_value=150.0, value=42.0)
        k = st.number_input("Potassium (K)", min_value=0.0, max_value=210.0, value=43.0)
        temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=55.0, value=20.8)
    with right:
        humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=82.0)
        ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5)
        rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=5000.0, value=202.9)

    submitted = st.form_submit_button("Predict crop", type="primary", use_container_width=True)

if submitted:
    input_data = pd.DataFrame([{
        "n": n,
        "p": p,
        "k": k,
        "temperature": temperature,
        "humidity": humidity,
        "ph": ph,
        "rainfall": rainfall
    }])[metadata["features"]]

    prediction = model.predict(input_data)[0]
    st.success(f"Recommended crop prediction: **{str(prediction).title()}**")

    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(input_data)[0]
        ranking = pd.DataFrame({
            "Crop": model.classes_,
            "Model score": scores
        }).sort_values("Model score", ascending=False).head(5)
        ranking["Model score"] = ranking["Model score"].map(lambda value: f"{value:.2%}")
        st.subheader("Top 5 model scores")
        st.dataframe(ranking, use_container_width=True, hide_index=True)
        st.caption("Model scores are not guarantees of crop suitability or harvest success.")

st.divider()
st.subheader("Project information")
st.write(f"**Model:** {metadata['model_name']}")
st.write("**Input features:** N, P, K, temperature, humidity, pH and rainfall.")
st.info(
    "Educational demonstration only. Validate predictions using local soil tests "
    "and qualified agricultural advice before making farming decisions."
)
