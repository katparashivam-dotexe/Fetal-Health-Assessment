# AI-Based Fetal Health Assessment Using CTG Signals

An end-to-end Machine Learning project that classifies fetal health patterns into **Normal, Suspect, and Pathological** categories using features extracted from Cardiotocography (CTG) data.

## Project Overview

Cardiotocography (CTG) is a technique used to monitor fetal heart rate and uterine contractions.

This project uses machine learning algorithms to analyze numerical CTG features and predict one of three fetal health categories.

The objective is to explore how machine learning can support the analysis of CTG patterns through classification and model explainability.

## Dataset

- **Source:** [UCI Machine Learning Repository – Cardiotocography](https://archive.ics.uci.edu/dataset/193/cardiotocography)
- **Total records:** 2,126
- **Input features:** 21
- **Target variable:** NSP
- **Prediction classes:**
  - 1 – Normal
  - 2 – Suspect
  - 3 – Pathological

The `CLASS` column is excluded from model training to prevent target leakage.

## Machine Learning Workflow

1. Dataset collection and exploration
2. Exploratory Data Analysis (EDA)
3. Data preprocessing and duplicate removal
4. Feature analysis and correlation analysis
5. Training multiple classification algorithms
6. Baseline model comparison
7. Hyperparameter tuning using GridSearchCV
8. Final model evaluation
9. Model explainability using SHAP
10. Interactive prediction dashboard using Streamlit

## Algorithms Used

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)

Hyperparameter tuning was performed using stratified 5-fold cross-validation, with Macro F1 as the optimization metric.

## Model Evaluation

The models are evaluated using:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Pathological Class Recall
- Confusion Matrix

Macro F1 is used to account for performance across all three classes, including minority classes.

## Explainable AI

SHAP (SHapley Additive exPlanations) is used to examine how input features influence the model's predictions, with particular attention to the Pathological class.

## Interactive Dashboard

The Streamlit application allows users to:

- Enter 21 CTG feature values.
- View valid input ranges.
- Generate a predicted fetal health category.
- Explore model predictions interactively.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- SHAP
- Streamlit
- Joblib

## Running the Project

Clone the repository:

```bash
git clone https://github.com/katparashivam-dotexe/Fetal-Health-Assessment.git
cd Fetal_Health_Assessment
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch the dashboard:

```bash
streamlit run app.py
```

## Project Limitations

- The model uses pre-extracted numerical CTG features rather than raw CTG signals.
- The dataset contains 2,126 records and may not represent all clinical populations.
- Model predictions are dependent on the quality and distribution of the training dataset.
- SHAP explanations describe model behavior, not clinical causation.
- This project is an educational machine learning prototype and is not clinically validated.
- It must not be used for medical diagnosis or treatment decisions.

## Disclaimer

This project is developed for educational and research purposes only. It is not a medical device or a substitute for professional medical evaluation.

## Author

Developed as a Machine Learning portfolio project.