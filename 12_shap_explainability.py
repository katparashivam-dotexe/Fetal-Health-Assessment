import pandas as pd
import numpy as np
import joblib
import shap

import matplotlib.pyplot as plt
from pathlib import Path

# 1. Load test data

X_test = pd.read_csv("data/processed/X_test.csv")

# 2. Read final model comparison

comparison = pd.read_csv("data/final_model_comparison.csv")

# Select the tuned model with the highest Macro F1
tuned_results = comparison[
    comparison["Model"].str.contains("Tuned")
]

best_name = tuned_results.sort_values(
    by="Macro F1",
    ascending=False
).iloc[0]["Model"]

print("Selected candidate:", best_name)

# 3. Load selected model

filename = best_name.lower().replace(" ", "_")

model = joblib.load(
    f"models/tuned/{filename}.pkl"
)

# 4. Select a small background and explanation sample

background = X_test.sample(
    n=min(30, len(X_test)),
    random_state=42
)

X_explain = X_test.sample(
    n=min(50, len(X_test)),
    random_state=21
)

# 5. Define model output function

# SVM does not have predict_proba unless probability=True.
# For SVM, we explain its decision scores instead.

if hasattr(model, "predict_proba"):
    predict_function = model.predict_proba
    output_description = "Predicted class probabilities"

else:
    predict_function = model.decision_function
    output_description = "Decision scores"

print("Explaining:", output_description)

# 6. Create SHAP explainer

explainer = shap.Explainer(
    predict_function,
    background
)

# 7. Calculate SHAP values

shap_values = explainer(
    X_explain,
    max_evals=2 * X_test.shape[1] + 1
)

# 8. Identify Pathological class output

classes = model.classes_

pathological_index = list(classes).index(3)

pathological_shap = shap_values[:, :, pathological_index]

# 9. Save global SHAP summary plot

Path("data/shap").mkdir(
    parents=True,
    exist_ok=True
)

plt.figure()

shap.plots.beeswarm(
    pathological_shap,
    max_display=15,
    show=False
)

plt.title("SHAP Feature Impact - Pathological Class")
plt.tight_layout()

plt.savefig(
    "data/shap/pathological_shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# 10. Save SHAP bar plot

plt.figure()

shap.plots.bar(
    pathological_shap,
    max_display=15,
    show=False
)

plt.title("Feature Importance - Pathological Class")
plt.tight_layout()

plt.savefig(
    "data/shap/pathological_shap_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nSHAP analysis completed!")
print("Visualisations saved inside data/shap/")