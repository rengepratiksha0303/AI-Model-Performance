import streamlit as st
import pandas as pd
import numpy as np
import pickle
from tensorflow.keras.models import load_model

st.set_page_config(
    page_title="AI Models Benchmark – ANN Predictor",
    layout="centered"
)

st.title("🤖 AI Models Benchmark Predictor (ANN)")
st.write("Predict model **Accuracy / Performance Score** using an Artificial Neural Network")

# Load model and scaler
model = load_model("ai_benchmark_ann_model.h5")

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Load dataset (for feature reference)
df = pd.read_csv("ai-models-benchmark-dataset-2026-latest.csv")

st.subheader("📊 Dataset Preview")
st.dataframe(df.head())

# Select numeric columns only
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

st.subheader("🔢 Select Features")
selected_features = st.multiselect(
    "Choose input features",
    numeric_cols,
    default=numeric_cols[:-1]
)

target_column = st.selectbox(
    "Target Column (Predicted)",
    numeric_cols,
    index=len(numeric_cols) - 1
)

st.divider()

st.subheader("🧪 Enter Feature Values")

input_data = []
for col in selected_features:
    val = st.number_input(f"{col}", float(df[col].mean()))
    input_data.append(val)

if st.button("Predict"):
    X = np.array(input_data).reshape(1, -1)
    X_scaled = scaler.transform(X)

    prediction = model.predict(X_scaled)

    s
