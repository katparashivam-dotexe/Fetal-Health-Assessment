import pandas as pd
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load training and testing datasets

X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")

y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()


# 2. Feature scaling

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 3. Create Logistic Regression model

model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=42
)


# 4. Train the model

model.fit(X_train_scaled, y_train)


# 5. Make predictions

y_pred = model.predict(X_test_scaled)


# 6. Evaluate model

accuracy = accuracy_score(y_test, y_pred)

print("\n--- LOGISTIC REGRESSION RESULTS ---")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=[1, 2, 3],
        target_names=[
            "Normal",
            "Suspect",
            "Pathological"
        ],
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(confusion_matrix(y_test, y_pred, labels=[1, 2, 3]))


# 7. Save trained model and scaler

import joblib

Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/logistic_regression.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("\nModel and scaler saved successfully!")