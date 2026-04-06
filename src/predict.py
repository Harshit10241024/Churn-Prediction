# predict.py
import pickle
import pandas as pd

def predict(sample):
    # load all
    with open('models/model.pkl', 'rb') as f:
        model = pickle.load(f)

    with open('models/columns.pkl', 'rb') as f:
        columns = pickle.load(f)

    with open('models/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)

    df = pd.DataFrame([sample])

    # add missing columns
    for col in columns:
        if col not in df:
            df[col] = 0

    # ensure order
    df = df[columns]

    # scale
    df = scaler.transform(df)

    result = model.predict(df)

    return result[0]