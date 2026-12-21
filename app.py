import streamlit as st
import pandas as pd
import joblib

from pathlib import Path


# -----------------------------------
# 1. Page configuration
# -----------------------------------

st.set_page_config(
    page_title="Fetal Health Assessment",
    page_icon="",
    layout="wide"
)

st.title("AI-Based Fetal Health Assessment")
st.write(
    "A machine learning prototype that classifies "
    "fetal health patterns using CTG features."
)

st.divider()


# -----------------------------------
# 2. Load training data and model
# -----------------------------------

@st.cache_resource
def load_model():

    comparison = pd.read_csv(
        "data/final_model_comparison.csv"
    )

    tuned_results = comparison[
        comparison["Model"].str.contains(
            "Tuned",
            case=False,
            na=False
        )
    ]

    best_name = tuned_results.sort_values(
        by="Macro F1",
        ascending=False
    ).iloc[0]["Model"]

    filename = best_name.lower().replace(" ", "_")

    model_path = Path(
        f"models/tuned/{filename}.pkl"
    )

    model = joblib.load(model_path)

    return model, best_name


@st.cache_data
def load_training_data():

    return pd.read_csv(
        "data/processed/X_train.csv"
    )


model, model_name = load_model()
X_train = load_training_data()


# -----------------------------------
# 3. Feature descriptions
# -----------------------------------

feature_descriptions = {
    "LB": "Baseline fetal heart rate.",
    "AC": "Number of accelerations per second.",
    "FM": "Number of fetal movements per second.",
    "UC": "Number of uterine contractions per second.",
    "DL": "Number of light decelerations per second.",
    "DS": "Number of severe decelerations per second.",
    "DP": "Number of prolonged decelerations per second.",
    "ASTV": "Percentage of time with abnormal short-term variability.",
    "MSTV": "Mean value of short-term variability.",
    "ALTV": "Percentage of time with abnormal long-term variability.",
    "MLTV": "Mean value of long-term variability.",
    "Width": "Width of the fetal heart rate histogram.",
    "Min": "Minimum fetal heart rate in the histogram.",
    "Max": "Maximum fetal heart rate in the histogram.",
    "Nmax": "Number of histogram peaks.",
    "Nzeros": "Number of histogram zeroes.",
    "Mode": "Most frequent fetal heart rate value.",
    "Mean": "Average fetal heart rate.",
    "Median": "Median fetal heart rate.",
    "Variance": "Variance of the fetal heart rate histogram.",
    "Tendency": "Histogram tendency."
}


# -----------------------------------
# 4. Display project information
# -----------------------------------

with st.sidebar:

    st.header("About the project")

    st.write(
        "This application uses a trained "
        "machine learning model to classify "
        "CTG feature data."
    )

    st.divider()

    st.write("**Selected model:**")
    st.write(model_name)

    st.write("**Input features:** 21")

    st.write("**Prediction classes:**")
    st.write("- Normal")
    st.write("- Suspect")
    st.write("- Pathological")


# -----------------------------------
# 5. Input form
# -----------------------------------

st.subheader("Enter CTG Feature Values")

st.write(
    "The values are initialized using the training "
    "dataset medians. Adjust them to explore how "
    "the model responds to different inputs."
)

input_values = {}

# Features that should accept decimal values
decimal_features = [
    "AC", "FM", "UC", "DL", "DS", "DP",
    "MSTV", "MLTV"
]

with st.form("ctg_input_form"):

    columns = st.columns(3)

    for i, feature in enumerate(X_train.columns):

        column = columns[i % 3]

        minimum = float(X_train[feature].min())
        maximum = float(X_train[feature].max())
        median = float(X_train[feature].median())

        if feature in decimal_features:

            minimum = float(minimum)
            maximum = float(maximum)
            step = 0.001
            default_value = float(round(median, 3))
            input_format = "%.3f"

        else:

            minimum = int(minimum)
            maximum = int(maximum)
            step = 1
            default_value = int(round(median))
            input_format = "%d"

        with column:

            st.caption(
                f"Allowed range: {minimum} to {maximum}"
            )

            input_values[feature] = st.number_input(
                label=feature,
                min_value=minimum,
                max_value=maximum,
                value=default_value,
                step=step,
                format=input_format,
                help=feature_descriptions.get(
                    feature,
                    "CTG input feature."
                )
            )

    st.divider()

    submitted = st.form_submit_button(
        "Assess Fetal Health",
        use_container_width=True
    )

# -----------------------------------
# 6. Prediction
# -----------------------------------

if submitted:

    input_df = pd.DataFrame(
        [input_values],
        columns=X_train.columns
    )

    prediction = int(model.predict(input_df)[0])

    class_names = {
        1: "Normal",
        2: "Suspect",
        3: "Pathological"
    }

    result = class_names[prediction]

    st.divider()
    st.subheader("Assessment Result")

    if prediction == 1:

        st.success(
            "Predicted category: Normal"
        )

    elif prediction == 2:

        st.warning(
            "Predicted category: Suspect"
        )

    else:

        st.error(
            "Predicted category: Pathological"
        )

    st.write(
        f"**Model prediction:** {result}"
    )

    st.caption(
        "This result is generated by a machine learning "
        "model and is not a clinical diagnosis."
    )


# -----------------------------------
# 7. Important disclaimer
# -----------------------------------

st.divider()

st.subheader("Important Information")

st.info(
    "This is an educational machine learning prototype. "
    "It uses pre-extracted CTG features from a public dataset. "
    "It does not process live CTG signals and must not be used "
    "to make medical decisions. Clinical interpretation "
    "requires qualified healthcare professionals."
)