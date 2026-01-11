import pandas as pd
import joblib
import os
import yaml

with open("src\models\configs\config.yaml") as f:
    config = yaml.safe_load(f)

MODEL_PATH = config["model_path"]

# Load trained model
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}")

    
model = joblib.load(MODEL_PATH)
print("Model Loaded!")

def predict_anomalies(df):
    features = df[['cost']].values
    predictions = model.predict(features)
    #Isolation_Forest: -1 = anomaly, 1 = normal
    df['anomaly']=predictions
    df['anomaly'] = df['anomaly'].map({1:0,-1:1})
    return df

if __name__=="__main__":
    df_test = pd.read_csv(config['data_path']).head(50)
    df_pred = predict_anomalies(df_test)
    print(df_pred.head())
    