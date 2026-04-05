import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Healthcare AI Dashboard", layout="wide")

st.title("🩺 Multimodal Healthcare Decision Support System")

st.markdown("AI powered diagnosis using medical imaging, clinical data and NLP")

# Metrics
col1, col2, col3 = st.columns(3)

col1.metric("Model Accuracy", "92.9%")
col2.metric("Patients Analyzed", "5216")
col3.metric("System Status", "Active")

st.divider()

# Example chart
data = pd.DataFrame({
    "Model":["CNN","Multimodal"],
    "Accuracy":[0.83,0.93]
})

fig = px.bar(data, x="Model", y="Accuracy", color="Model",
             title="Model Performance Comparison")

st.plotly_chart(fig, use_container_width=True)