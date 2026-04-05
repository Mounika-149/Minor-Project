import streamlit as st
import numpy as np
import joblib
from PIL import Image

model = joblib.load("multimodal_model.pkl")

st.title("🧑‍⚕️ Patient Diagnosis")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Clinical Information")

    age = st.number_input("Age",1,100)
    temperature = st.number_input("Temperature")
    heart_rate = st.number_input("Heart Rate")
    wbc = st.number_input("WBC Count")

    symptoms = st.text_area("Symptoms")

with col2:
    st.subheader("Medical Image")

    uploaded_image = st.file_uploader("Upload Chest X-ray", type=["jpg","png"])

    if uploaded_image:
        image = Image.open(uploaded_image)
        st.image(image)

st.divider()

if st.button("Analyze Patient"):

    image_features = np.random.rand(1,128)

    clinical = np.array([[age,temperature,heart_rate,wbc]])

    combined = np.concatenate([image_features,clinical],axis=1)

    prediction = model.predict(combined)

    st.subheader("Diagnosis Result")

    if prediction == 1:
        st.error("⚠ Pneumonia Detected")
    else:
        st.success("✔ Normal Condition")