import pandas as pd
import joblib

from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# 1. Load untouched test data

X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()


# 2. Load baseline models

baseline_models = {
    "Logistic Regression": joblib.load(
        "models/logistic_regression.pkl"
    ),
    "Decision Tree": joblib.load(
        "models/decision_tree.pkl"
    ),
    "Random Forest": joblib.load(
        "models/random_forest.pkl"
    ),
    "SVM": joblib.load(
        "models/svm.pkl"
    )
}

# Load baseline scalers
lr_scaler = joblib.load("models/scaler.pkl")
svm_scaler = joblib.load("models/svm_scaler.pkl")


# 3. Load tuned models

tuned_models = {
    "Logistic Regression Tuned": joblib.load(
        "models/tuned/logistic_regression_tuned.pkl"
    ),
    "Decision Tree Tuned": joblib.load(
        "models/tuned/decision_tree_tuned.pkl"
    ),
    "Random Forest Tuned": joblib.load(
        "models/tuned/random_forest_tuned.pkl"
    ),
    "SVM Tuned": joblib.load(
        "models/tuned/svm_tuned.pkl"
    )
}


# 4. Prepare baseline testing data

X_test_lr = lr_scaler.transform(X_test)
X_test_svm = svm_scaler.transform(X_test)


# 5. Evaluate models

results = []

all_models = {}

for name, model in baseline_models.items():
    all_models[name] = model

for name, model in tuned_models.items():
    all_models[name] = model


for name, model in all_models.items():

    if name == "Logistic Regression":
        predictions = model.predict(X_test_lr)

    elif name == "SVM":
        predictions = model.predict(X_test_svm)

    else:
        predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    pathological_recall = recall_score(
        y_test,
        predictions,
        labels=[3],
        average="macro",
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": round(accuracy, 4),
        "Macro Precision": round(precision, 4),
        "Macro Recall": round(recall, 4),
        "Macro F1": round(f1, 4),
        "Pathological Recall": round(pathological_recall, 4)
    })

    # Save confusion matrix
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[1, 2, 3]
    )

    filename = name.lower().replace(" ", "_")

    pd.DataFrame(
        matrix,
        index=["Actual Normal", "Actual Suspect", "Actual Pathological"],
        columns=["Predicted Normal", "Predicted Suspect", "Predicted Pathological"]
    ).to_csv(
        f"data/{filename}_confusion_matrix.csv"
    )

    print(f"\n--- {name} ---")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[1, 2, 3],
            target_names=[
                "Normal",
                "Suspect",
                "Pathological"
            ],
            zero_division=0
        )
    )


# 6. Create comparison table

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="Macro F1",
    ascending=False
)

print("\n========== FINAL MODEL COMPARISON ==========")

print(comparison.to_string(index=False))


# 7. Save results

Path("data").mkdir(exist_ok=True)

comparison.to_csv(
    "data/final_model_comparison.csv",
    index=False
)

print("\nFinal evaluation completed!")