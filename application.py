import os
import pandas as pd
import pickle
import streamlit as st

# =========================
# LOAD MODEL & DATA
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = pickle.load(open(os.path.join(BASE_DIR, "LinearRegressionModel.pkl"), "rb"))
car = pd.read_csv(os.path.join(BASE_DIR, "Cleaned_Car_data.csv"))

# =========================
# STREAMLIT APP
# =========================
st.title("Car Price Predictor")

companies = sorted(car['company'].unique())
company = st.selectbox("Select Company", companies)

# Get models for selected company
models = sorted(car[car['company'] == company]['name'].unique())
car_model = st.selectbox("Select Car Model", models)

years = sorted(car['year'].unique(), reverse=True)
year = st.selectbox("Select Year", years)

kms_driven = st.number_input("Kilometers Driven", min_value=0, value=0)

fuel_types = sorted(car['fuel_type'].unique())
fuel_type = st.selectbox("Select Fuel Type", fuel_types)

if st.button("Predict Price"):
    input_df = pd.DataFrame([{
        'name': car_model,
        'company': company,
        'year': year,
        'kms_driven': kms_driven,
        'fuel_type': fuel_type
    }])

    prediction = model.predict(input_df)[0]
    st.success(f"Predicted Price: ₹{int(prediction)}")
