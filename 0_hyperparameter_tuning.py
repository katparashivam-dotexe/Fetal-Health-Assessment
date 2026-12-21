import pandas as pd
import joblib

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
    recall_score
)


# 1. Load training data only

X_train = pd.read_csv("data/processed/X_train.csv")
y_train = pd.read_csv("data/processed/y_train.csv").squeeze()


# 2. Define cross-validation strategy

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# 3. Define models and hyperparameters

models = {

    "Logistic Regression": {
        "pipeline": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced",
                max_iter=3000
            ))
        ]),

        "params": {
            "model__C": [0.01, 0.1, 1, 10, 100]
        }
    },


    "Decision Tree": {
        "pipeline": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=42
        ),

        "params": {
            "max_depth": [3, 5, 7, 10, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4]
        }
    },


    "Random Forest": {
        "pipeline": RandomForestClassifier(
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

        "params": {
            "n_estimators": [100, 200, 300],
            "max_depth": [5, 10, None],
            "min_samples_leaf": [1, 2, 4]
        }
    },


    "SVM": {
        "pipeline": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                class_weight="balanced"
            ))
        ]),

        "params": {
            "model__C": [0.1, 1, 10],
            "model__gamma": ["scale", 0.01, 0.1],
            "model__kernel": ["rbf"]
        }
    }
}


# 4. Perform hyperparameter tuning

best_models = []
Path("models/tuned").mkdir(parents=True, exist_ok=True)

for name, config in models.items():

    print("\nTuning:", name)

    grid = GridSearchCV(
        estimator=config["pipeline"],
        param_grid=config["params"],
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        verbose=1
    )

    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_

    # Save best model
    filename = name.lower().replace(" ", "_")

    joblib.dump(
        best_model,
        f"models/tuned/{filename}_tuned.pkl"
    )

    best_models.append({
        "Model": name,
        "Best Parameters": str(grid.best_params_),
        "Best CV Macro F1": round(grid.best_score_, 4)
    })

    print("Best Parameters:", grid.best_params_)
    print("Best CV Macro F1:", round(grid.best_score_, 4))


# 5. Save tuning results

results = pd.DataFrame(best_models)

results.to_csv(
    "data/hyperparameter_tuning_results.csv",
    index=False
)

print("\n========== TUNING RESULTS ==========")
print(results.to_string(index=False))

print("\nAll tuned models saved successfully!")