import json
import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "energy_consumption_model.joblib"
META_PATH = BASE_DIR / "meta.json"

st.set_page_config(
    page_title="Appliance Energy Consumption Predictor",
    page_icon="⚡",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

def load_metadata():
    with open(META_PATH, "r", encoding="utf-8") as file:
        return json.load(file)

st.title("⚡ Household Appliance Energy Consumption Prediction")
st.write(
    "Enter the environmental and time-related values below to predict "
    "household appliance energy consumption."
)

if not MODEL_PATH.exists():
    st.error("Model file not found. Keep energy_consumption_model.joblib in the same folder as app.py.")
    st.stop()

if not META_PATH.exists():
    st.error("meta.json not found. Keep it in the same folder as app.py.")
    st.stop()

metadata = load_metadata()
model = load_model()
feature_names = metadata["features"]

st.caption("Model: Random Forest Regressor | Prediction target: Appliances")

with st.form("prediction_form"):
    st.subheader("Enter input values")

    st.info(
        "Use the same units and feature meanings as in your original dataset. "
        "Hour should be 0–23, Weekday should be 0–6, and Month should be 1–12."
    )

    cols = st.columns(3)
    input_values = {}

    for index, feature in enumerate(feature_names):
        with cols[index % 3]:
            if feature == "Hour":
                value = st.number_input(feature, min_value=0, max_value=23, value=12, step=1)
            elif feature == "Weekday":
                value = st.number_input(feature, min_value=0, max_value=6, value=0, step=1)
            elif feature == "Month":
                value = st.number_input(feature, min_value=1, max_value=12, value=1, step=1)
            else:
                value = st.number_input(feature, value=0.0, format="%.4f")
            input_values[feature] = value

    submitted = st.form_submit_button("Predict Energy Consumption", type="primary")

if submitted:
    input_df = pd.DataFrame([input_values], columns=feature_names)

    try:
        prediction = model.predict(input_df)[0]
        st.success("Prediction completed!")
        st.metric(
            label="Predicted Appliance Energy Consumption",
            value=f"{prediction:.2f}"
        )
        st.caption(
            "The result is the model's predicted value in the same unit as the "
            "Appliances target column in the training dataset."
        )
    except Exception as error:
        st.error(f"Prediction failed: {error}")
        st.warning(
            "Check that the model file and feature order match the training setup."
        )

with st.expander("About this project"):
    st.write(metadata.get("description", "Household appliance energy consumption prediction."))
    st.write("The app uses the trained model supplied with this project.")
