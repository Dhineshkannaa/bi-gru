import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.metrics import r2_score, mean_absolute_percentage_error
import warnings
import os

warnings.filterwarnings("ignore", category=UserWarning)

st.set_page_config(page_title="Electricity Load Forecasting", layout="wide")
st.title("Electricity Load Forecasting using Bi-GRU + Transformer")

st.markdown("""
### Overview
This application demonstrates electricity load prediction using a trained **Bi-GRU + Transformer** model.  
It performs two main tasks:
1. **Model Evaluation** – compares predicted and actual load values on historical data.  
2. **Forecasting** – predicts the **next 48 half-hour intervals** using the most recent data points.
""")

# Load model efficiently
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("my_model.keras")

model = load_model()

# Step 1: Upload Data
st.subheader("Step 1: Upload CSV Data")
uploaded_file = st.file_uploader("Upload the CSV file containing electricity load data", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    df.columns = df.columns.str.strip()
    st.write("Raw Data Preview:")
    st.dataframe(df.head())

    # Detect target column automatically
    target_col = next((c for c in df.columns if "KWH" in c or "kWh" in c), None)

    if not target_col:
        st.error("No 'KWH' or 'kWh' column found in the uploaded file.")
    else:
        st.success(f"Detected target column: {target_col}")

        # Step 2: Data Cleaning
        st.subheader("Step 2: Data Cleaning")
        df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
        df.dropna(subset=[target_col], inplace=True)
        st.write("Cleaned Data Preview (last 10 rows):")
        st.dataframe(df.tail(10))

        # Step 3: Model Evaluation
        st.subheader("Step 3: Model Evaluation on Existing Data")

        def create_sequences(data, seq_len=48):
            X, y = [], []
            for i in range(len(data) - seq_len):
                X.append(data[i:i + seq_len])
                y.append(data[i + seq_len])
            return np.array(X), np.array(y)

        data = df[target_col].values.astype(np.float32)

        if len(data) < 96:
            st.warning("Not enough data for proper evaluation (need at least 96 points).")
        else:
            data = data[-1500:]  # Limit data for speed
            X, y = create_sequences(data)
            X = X.reshape((X.shape[0], X.shape[1], 1))

            cache_file = "evaluation_cache.npz"

            # Cache predictions locally
            if os.path.exists(cache_file):
                cache = np.load(cache_file)
                preds, r2, mape = cache["preds"], cache["r2"], cache["mape"]
                st.info("Loaded cached evaluation results for faster performance.")
            else:
                with st.spinner("Evaluating model performance (first run will take longer)..."):
                    batch_size = 128  # speed boost
                    y_pred = model.predict(X, batch_size=batch_size, verbose=0).flatten()
                    y_pred = np.maximum(y_pred, 0)
                    r2 = r2_score(y, y_pred)
                    mape = mean_absolute_percentage_error(y, y_pred) * 100
                    np.savez(cache_file, preds=y_pred, r2=r2, mape=mape)
                    preds = y_pred
                st.success("Evaluation complete and cached for future runs.")

            st.write(f"R² Score: {r2:.4f}")
            st.write(f"MAPE: {mape:.2f}%")

            st.line_chart({
                "Actual Load": y[-200:],
                "Predicted Load": preds[-200:]
            })
            st.caption("Comparison of actual vs. predicted load for the last 200 points.")

        # Step 4: Forecasting
        st.subheader("Step 4: Preparing Last 48 Points")
        last_48 = df[target_col].values[-48:]
        if len(last_48) < 48:
            st.error("Not enough data (need at least 48 points).")
        else:
            st.dataframe(pd.DataFrame(last_48, columns=["Last 48 Load Values (kWh)"]))

            st.subheader("Step 5: Forecasting Next 48 Intervals")
            seq_tf = tf.convert_to_tensor(last_48.reshape(1, 48, 1), dtype=tf.float32)
            future_preds = []

            for _ in range(48):
                pred = model(seq_tf, training=False).numpy()[0, 0]
                pred = max(pred, 0)
                future_preds.append(pred)
                next_val = tf.convert_to_tensor([[[pred]]], dtype=tf.float32)
                seq_tf = tf.concat([seq_tf[:, 1:, :], next_val], axis=1)

            st.success("Forecast completed successfully.")
            st.dataframe(pd.DataFrame(future_preds, columns=["Predicted Load (kWh)"]))

            st.subheader("Step 6: Forecast Visualization")
            st.line_chart(future_preds)

            st.markdown("""""")
