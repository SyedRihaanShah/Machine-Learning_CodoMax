import streamlit as st 
import pandas as pd 
import joblib


# Loadint the pre trained model using joblib to make predictions for new random data 
model = joblib.load('grade_prediction.pkl')

#Creating a title of the web app 
st.title("Student Grade Prediction Using Linear Regression Model")

#Creating a numerical input box for user to input the study hours 
hours = st.number_input(
    'Enter Study Hours: ',
    min_value=0.0,
    max_value=10.0,
    step=0.1
)

#If the user enter and sumbits the data 
if st.button('Predict'):
    input_data = pd.DataFrame({
        'Study_hours' : [hours]
    })

    prediction  = model.predict(input_data)[0]
    
    st.success(f'Predicted Grade : {prediction:.2f}')

st.warning("""
⚠️ Please Note:
- This prediction is an estimate and may not reflect actual academic performance.
- The model uses only study hours; other factors are not considered.
- Predictions are most reliable for inputs within the training range (0–10 hours).
- This project is for educational/demo purposes only.
""")
st.info("""
Model Performance:
R² ≈ 0.68
MAE ≈ 7.95 marks
""")