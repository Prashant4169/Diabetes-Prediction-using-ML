import streamlit as st
import pandas as pd
import joblib
import numpy as np

model = joblib.load("diabetes_model.pkl")

st.title("Diabetes Prediction System")

age = st.number_input("Age", min_value=0, max_value=120)

hypertension = st.selectbox("Hypertension", [0, 1])

heart_disease = st.selectbox("Heart Disease", [0, 1])

smoking_history = st.selectbox(
    "Smoking History",
    ["never", "No Info", "current", "former", "ever", "not current"]
)

bmi = st.number_input("BMI", min_value=0.0)

blood_glucose_level = st.number_input(
    "blood glucose level",
    min_value=0
)

if st.button("Predict"):

    input_data = pd.DataFrame({
        'age': [age],
        'hypertension': [hypertension],
        'heart_disease': [heart_disease],
        'smoking_history': [smoking_history],
        'bmi_log': [np.log(bmi)],
        'blood_glucose_level_log': [np.log(blood_glucose_level)]
    })

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("High Risk of Diabetes")
    else:
        st.success("Low Risk of Diabetes")