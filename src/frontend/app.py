import streamlit as st
import pandas as pd

import sys
import os
from pathlib import Path

# Add project root to PYTHONPATH
ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT_DIR))

# tri = pd.DataFrame({"cost":[22,35,87]})
# tri
from src.inference.predict import predict_anomalies

# predict_anomalies(tri)

# pd.DataFrame({"Data":[22,35,87]})

# 1. Get the absolute path to the '3. cost_anomaly_system' directory
# This assumes your current script is in a subfolder of the project
root_path = Path(os.getcwd()).resolve().parents[0]
root_path

# 2. Add that root to sys.path
if str(root_path) not in sys.path:
    sys.path.append(str(root_path))

# 3. Now you can import from src
st.title("Cost Anomaly  Detection System")
st.write("Upload a csv file with columns:'date','product_id', 'cost'")

uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("Data_Preview")
    st.dataframe(df.head())
    
    df_result = predict_anomalies(df)
    st.write("Prediction results: 1 = anomaly, 0 = normal :-")
    st.dataframe(df_result.head(50))
    
    csv = df_result.to_csv(index=False)
    st.download_button(
        label = "Download Predictions as csv",
        data = csv,
        file_name="Prediction_csv",
        mime="text\csv"
    )
