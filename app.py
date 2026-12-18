import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st
import pickle
from xgboost import XGBClassifier

best_model = pickle.load(open('XGB.pkl','rb'))

# Get the input values from fetures
st.title("Diabetes Prediction")

st.write("please Enter the Following Information:")

st.sidebar.header("Input Features(add your data)")

PG = st.sidebar.number_input('Pregnancies',min_value= 0, max_value=20, value= 3)
GL = st.sidebar.number_input('Glucose',min_value= 0, max_value=200, value= 120)
BP = st.sidebar.number_input('BloodPressure',min_value= 0, max_value=150, value= 70)
ST = st.sidebar.number_input('SkinThickness',min_value=0 , max_value=100, value = 20)
IN = st.sidebar.number_input('Insulin', min_value= 0 , max_value=850, value = 100)
BMI = st.sidebar.number_input('BMI',min_value=0.0, max_value= 67.1, value = 25.0)
DPF = st.sidebar.number_input('DiabetesPedigreeFunction',min_value=0.0, max_value=2.5, value= 0.5)
AGE = st.sidebar.number_input('Age',min_value=0, max_value=120 , value=30)

# convert the input values into a dataframe
input_data = pd.DataFrame({
    'Pregnancies' :[PG],
    'Glucose' : [GL],
    'BloodPressure' : [BP],
    'SkinThickness' : [ST],
    'Insulin' : [IN],
    'BMI' : [BMI],
    'DiabetesPedigreeFunction' : [DPF],
    'Age':[AGE]
})

# make prediction using the trained model

prediction = best_model.predict(input_data)

if st.button("Prediction"):
    if prediction[0] == 1:
        st.error("The patient is likely to have diabetes.")
    else:
        st.error("The patient is unlikely to have diabetes.")
