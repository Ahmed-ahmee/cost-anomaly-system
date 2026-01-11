import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import joblib
import os
import yaml
from pathlib import Path

# 1. Get the directory of the current file (.py)
# If you are in a Jupyter Notebook (.ipynb), use os.getcwd() instead
current_dir = os.path.dirname(os.path.abspath(__file__))

# 2. Join it with the path to your config
# This goes UP or DOWN the folders correctly
config_path = os.path.join(current_dir, 'configs', 'config.yaml')

# 3. Debugging: This will print exactly WHERE Python is looking
print(f"Looking for config at: {config_path}")

with open(config_path, 'r') as f:
    config = yaml.safe_load(f)

DATA_PATH = config['data_path']
MODEL_PATH = config['model_path']
RANDOM_STATE = config['random_path']

DATA_PATH
df = pd.read_csv(DATA_PATH)
# print(df.head())

# Feature engineering
# (no features added for now)

features = df[['cost']].values

# Model: Train Isolation Forest
model = IsolationForest(
    n_estimators=100,
    contamination=0.01, #1% anomaly expected
    random_state=RANDOM_STATE
)
model.fit(features)
print("Model training completed")

# Save the Model
os.makedirs(os.path.dirname(MODEL_PATH),exist_ok=True)
joblib.dump(model,MODEL_PATH)
print(f'Model saved at {MODEL_PATH}')





