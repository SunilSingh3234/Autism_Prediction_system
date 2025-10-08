import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load model and encoders
model = joblib.load("best_model.pkl")
encoders = joblib.load("encoders.pkl")  # Must match what you used during training

st.title("🧩 Autism Prediction Web App")

st.write("Fill out the following details to predict autism likelihood:")

# --- Collect Inputs ---
A1_Score = st.selectbox('A1_Score', [0, 1])
A2_Score = st.selectbox('A2_Score', [0, 1])
A3_Score = st.selectbox('A3_Score', [0, 1])
A4_Score = st.selectbox('A4_Score', [0, 1])
A5_Score = st.selectbox('A5_Score', [0, 1])
A6_Score = st.selectbox('A6_Score', [0, 1])
A7_Score = st.selectbox('A7_Score', [0, 1])
A8_Score = st.selectbox('A8_Score', [0, 1])
A9_Score = st.selectbox('A9_Score', [0, 1])
A10_Score = st.selectbox('A10_Score', [0, 1])
age = st.slider('Age', 1, 100, 25)
gender = st.selectbox('Gender', ['m', 'f'])
ethnicity = st.selectbox('Ethnicity', ['White-European', 'Asian', 'Latino', 'Black', 'Other'])
jaundice = st.selectbox('Jaundice (newborn)', ['yes', 'no'])
austim = st.selectbox('Family Member with Autism', ['yes', 'no'])
contry_of_res = st.text_input('Country of Residence', 'United States')
used_app_before = st.selectbox('Used Screening App Before', ['yes', 'no'])
result = st.slider('Screening Test Result (0–10)', 0, 10, 6)
relation = st.selectbox('Relation', ['Self', 'Parent', 'Relative', 'Guardian'])

if st.button("🔍 Predict"):
    try:
        # Prepare DataFrame
        input_data = pd.DataFrame([{
            'A1_Score': A1_Score, 'A2_Score': A2_Score, 'A3_Score': A3_Score, 'A4_Score': A4_Score,
            'A5_Score': A5_Score, 'A6_Score': A6_Score, 'A7_Score': A7_Score, 'A8_Score': A8_Score,
            'A9_Score': A9_Score, 'A10_Score': A10_Score, 'age': age, 'gender': gender,
            'ethnicity': ethnicity, 'jaundice': jaundice, 'austim': austim,
            'contry_of_res': contry_of_res, 'used_app_before': used_app_before,
            'result': result, 'relation': relation
        }])

        # Apply encoders to categorical columns
        for col in input_data.columns:
            if col in encoders:
                input_data[col] = encoders[col].transform(input_data[col])

        # Make prediction
        prediction = model.predict(input_data)[0]
        prob = model.predict_proba(input_data)[0][1] if hasattr(model, "predict_proba") else None

        st.success(f"✅ Prediction: {'Autism' if prediction == 1 else 'No Autism'}")
        if prob:
            st.info(f"Model Confidence: {prob:.2%}")

    except Exception as e:
        st.error(f"❌ Prediction failed: {e}")
