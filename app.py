from asyncio import streams
import streamlit as st # type: ignore
import numpy as np # type: ignore
import joblib # type: ignore

# Load the scaler and model
scaler = joblib.load('scaler.pkl')  # Exact case-sensitive filename
model = joblib.load('model.pkl')

st.title("Real Estate Price Prediction App")
st.divider()

# User inputs
bed = st.number_input("Enter the number of bedrooms", value=2, step=1)
bath = st.number_input("Enter the number of bathrooms", value=2, step=1)
size = st.number_input("Enter the size of the house", value=1000, step=50)

st.divider()

# Prediction button
predictionbutton = st.button("Predict")

st.divider()

if predictionbutton:
    st.balloons()  # Correct spelling
    x = np.array([[bed, bath, size]])  # 2D array for scaler
    x_array = scaler.transform(x)
    prediction = model.predict(x_array)

    st.write(f"The prediction is {prediction[0]:.2f}")
    st.success(f"The price of the house is {prediction[0]}")
else:
    st.warning("Please fill all the fields")



    

