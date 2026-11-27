#--------------------------------------------------------
#
#   Importing required libraries
#
#--------------------------------------------------------

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "ML_Advertising_Agency.pkl"

st.set_page_config(page_title="Advertising Agency Dashboard")
st.title("Advertising Agency")
st.header("Advertising Sales Prediction")
st.write("Estimate sales from TV, radio, and newspaper advertising spend.")

if not MODEL_PATH.exists():
    st.error(
        "The trained model was not found. Run "
        '`python "Advertising Agency.py"` first.'
    )
    st.stop()

model = joblib.load(MODEL_PATH)

st.subheader("Advertising budget")
tv = st.number_input("TV spend", min_value=0.0, value=100.0, step=0.1)
radio = st.number_input("Radio spend", min_value=0.0, value=25.0, step=0.1)
newspaper = st.number_input("Newspaper spend", min_value=0.0, value=25.0, step=0.1)

if st.button("Predict sales"):
    advertising_spend = pd.DataFrame(
        {
            "TV": [tv],
            "radio": [radio],
            "newspaper": [newspaper],
        }
    )

    prediction = model.predict(advertising_spend)[0]
    st.metric("Estimated sales", f"{prediction:.2f}")

st.caption("Predictions are estimates from the trained linear regression model.")