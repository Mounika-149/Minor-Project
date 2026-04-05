import streamlit as st
import pandas as pd
import plotly.express as px

st.title("📊 Model Insights")

data = pd.DataFrame({
    "Model":["CNN","Multimodal"],
    "Accuracy":[0.83,0.93]
})

fig = px.bar(data, x="Model", y="Accuracy",
             title="Model Accuracy Comparison")

st.plotly_chart(fig, use_container_width=True)

st.write("""
The multimodal model integrates:
• Image features from CNN
• Clinical patient data
• EHR text information
""")