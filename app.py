import streamlit as st
import joblib
import numpy as np

# Load model
model = joblib.load("credit_model.pkl")

st.title("Credit Scoring Model")

age = st.number_input("Age", min_value=18, max_value=100)
job = st.number_input("Job (0-3)", min_value=0, max_value=3)
credit_amount = st.number_input("Credit Amount", min_value=0)
duration = st.number_input("Duration (months)", min_value=1)

if st.button("Predict Risk"):

    # Dummy values for remaining features
    features = np.array([[age, 0, job, 0, 0, 0, credit_amount, duration, 0]])

    prediction = model.predict(features)

    if prediction[0] == 1:
        st.error("Bad Credit Risk")
    else:
        st.success("Good Credit Risk")