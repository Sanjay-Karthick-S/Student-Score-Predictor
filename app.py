import streamlit as sl
import joblib as jl
import numpy as np

model=jl.load("model.pkl")
poly=jl.load("poly_transform.pkl")

sl.title("Student Score Predictor")
study_hours = sl.slider("Study Hours", 0.0, 12.0, 8.0, 0.5)
sleep_hours = sl.slider("Sleep Hours", 0.0, 12.0, 8.0, 0.5)

if(sl.button("Predict")):
    x_new=np.array([[study_hours,sleep_hours]])
    x_new_poly=poly.transform(x_new)
    pred=model.predict(x_new_poly)[0]
    pred=max(0,min(100,pred))

    sl.success(f"Predicted Score: **{pred:.2f}**")
