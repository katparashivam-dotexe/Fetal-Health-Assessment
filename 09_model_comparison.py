import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# 1. Load testing data

X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()


# 2. Load trained models

models = {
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


# 3. Load scalers

lr_scaler = joblib.load("models/scaler.pkl")
svm_scaler = joblib.load("models/svm_scaler.pkl")


# 4. Prepare testing data for scaled models

X_test_lr = lr_scaler.transform(X_test)
X_test_svm = svm_scaler.transform(X_test)


# 5. Evaluate all models

results = []

for name, model in models.items():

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

    # Recall specifically for Pathological class (NSP = 3)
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

    print("Confusion Matrix:")

    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=[1, 2, 3]
        )
    )


# 6. Create comparison table

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="Macro F1",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")

print(comparison.to_string(index=False))


# 7. Save results

comparison.to_csv(
    "data/model_comparison.csv",
    index=False
)

print("\nComparison saved successfully!")