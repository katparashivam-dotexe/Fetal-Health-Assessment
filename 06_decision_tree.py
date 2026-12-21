import pandas as pd
import joblib

from pathlib import Path
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load training and testing data

X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")

y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()


# 2. Create Decision Tree model

model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,
    class_weight="balanced",
    random_state=42
)


# 3. Train the model

model.fit(X_train, y_train)


# 4. Make predictions

y_pred = model.predict(X_test)


# 5. Evaluate model

accuracy = accuracy_score(y_test, y_pred)

print("\n--- DECISION TREE RESULTS ---")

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


# 6. Save the trained model

Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/decision_tree.pkl")

print("\nDecision Tree model saved successfully!")