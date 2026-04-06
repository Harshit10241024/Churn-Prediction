# train.py
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import pickle

def train_model(df):
    X = df.drop('Churn', axis=1)
    y = df['Churn']

    # save column names
    columns = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # accuracy
    y_pred = model.predict(X_test)
    print("✅ Accuracy:", accuracy_score(y_test, y_pred))

    # save everything
    with open('models/model.pkl', 'wb') as f:
        pickle.dump(model, f)

    with open('models/columns.pkl', 'wb') as f:
        pickle.dump(columns, f)

    with open('models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)

    print("🔥 Model, columns, scaler saved!")