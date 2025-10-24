import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from predict_knn import predict_digit, predict_digit_proba

st.set_page_config(page_title="Digit Recognition KNN", layout="centered")

st.title("🖊️ Handwritten Digit Recognition (KNN)")

st.write("Upload a digit image (28x28 pixel, flattened to CSV row) to predict.")

uploaded_file = st.file_uploader("📂 Upload CSV with one row (784 pixels)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file, header=None)

    if df.shape[1] == 784:  # 28x28 flattened image
        image_array = df.iloc[0].values

        # Prediction
        prediction = predict_digit(image_array)
        probs = predict_digit_proba(image_array)

        st.success(f"✅ Predicted Digit: **{prediction}**")

        # Show image
        st.image(image_array.reshape(28, 28), caption=f"Predicted: {prediction}", width=200)

        # Show probability chart
        st.subheader("📊 Prediction Probabilities")
        fig, ax = plt.subplots()
        ax.bar(range(10), probs)
        ax.set_xticks(range(10))
        ax.set_xlabel("Digits")
        ax.set_ylabel("Probability")
        st.pyplot(fig)

    else:
        st.error("❌ Uploaded CSV must have exactly 784 pixel values (28x28 image).")
