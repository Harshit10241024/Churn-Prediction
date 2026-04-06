# main.py
import os
from src.preprocess import load_data, preprocess
from src.train import train_model
from src.predict import predict

# Load data
df = load_data('data/churn_data.csv')

# Preprocess
df = preprocess(df)

# Train only if any required file is missing
if not os.path.exists('models/model.pkl') or \
   not os.path.exists('models/columns.pkl') or \
   not os.path.exists('models/scaler.pkl'):
    
    print("⚡ Training model...")
    train_model(df)
else:
    print("✅ Model already exists. Skipping training...")

# Prepare sample (BEST WAY 🔥)
X = df.drop('Churn', axis=1)
sample = X.iloc[0].to_dict()

# Predict
result = predict(sample)

print("🤔 Churn Prediction:", result)