# process.py
import pandas as pd

def load_data(path):
    return pd.read_csv(path)

def preprocess(df):
    df = df.drop(['customerID'], axis=1)

    # target convert
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    # numeric conversion
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df = df.dropna()

    # one-hot encoding
    df = pd.get_dummies(df, drop_first=True)

    return df