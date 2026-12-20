# Household Appliance Energy Consumption Prediction

A Streamlit application that uses a trained **Random Forest Regressor** to predict household appliance energy consumption.

## Project files

- `app.py` — Streamlit application.
- `energy_consumption_model.joblib` — Trained machine learning model.
- `meta.json` — Model details and the exact input feature order.
- `requirements.txt` — Python dependencies.

## Run locally

1. Keep all four files in the same folder.
2. Open a terminal in that folder.
3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the app:

   ```bash
   streamlit run app.py
   ```

5. Open the local URL shown in the terminal (usually `http://localhost:8501`).

## Model inputs

The model requires these 29 features, in this exact order:

`T1`, `RH_1`, `T2`, `RH_2`, `T3`, `RH_3`, `T4`, `RH_4`, `T5`, `RH_5`,
`T6`, `RH_6`, `T7`, `RH_7`, `T8`, `RH_8`, `T9`, `RH_9`, `T_out`,
`Press_mm_hg`, `RH_out`, `Windspeed`, `Visibility`, `Tdewpoint`, `rv1`,
`rv2`, `Hour`, `Weekday`, `Month`.

**Important:** The uploaded model does not use `date`, `Appliances` (the target), or `lights` as input features. `Hour`, `Weekday`, and `Month` are required engineered features. Enter values using the same units and definitions used in the training dataset.

## Model compatibility

The model artifact was saved with scikit-learn **1.6.1**. The requirements file pins that version to reduce model-loading compatibility issues. Use a compatible Python version and install the dependencies before running the app.

## Notes

- The prediction is expressed in the same unit as the `Appliances` target column in the original training data.
- This app is a prediction interface; it does not retrain the model.
- Do not share confidential project data or proprietary materials publicly.
