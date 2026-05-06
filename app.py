import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SEED = 42


@st.cache_resource
def train_model():
    columns = [
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
    ]
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

    df = pd.read_csv(url, header=None, names=columns, na_values="?").dropna()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col])
    df["target"] = (df["target"] > 0).astype(int)

    categorical = ["cp", "restecg", "slope", "thal"]
    continuous = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
    binary = ["sex", "fbs", "exang"]
    feature_order = categorical + continuous + binary

    X = df[feature_order]
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    preprocessor = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
            ("cont", StandardScaler(), continuous),
            ("bin", "passthrough", binary),
        ],
        verbose_feature_names_out=False,
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=SEED,
        n_jobs=-1,
    )

    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )
    pipeline.fit(X_train, y_train)

    feature_names = list(pipeline.named_steps["preprocessor"].get_feature_names_out())
    sample_patient = X_test.iloc[0].to_dict()
    return pipeline, feature_names, sample_patient


st.set_page_config(page_title="CardioAI Screening", layout="wide")

st.markdown(
    """
    <style>
    .block-container {max-width: 1180px; padding-top: 2rem;}
    .risk-ok {color:#137333; font-weight:700;}
    .risk-bad {color:#c1121f; font-weight:700;}
    div[data-testid="stMetricValue"] {font-size: 1.55rem;}
    .hint {color:#5f6368; font-size:0.92rem; margin-top:-0.5rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("CardioAI Heart Disease Screening")
st.caption("Local Streamlit dashboard for DS-3002 Assignment 4")

try:
    pipeline, feature_names, sample = train_model()
except Exception as exc:
    st.error("Could not load/train the model. Check your internet connection and installed packages.")
    st.exception(exc)
    st.stop()

sex_options = {"Female": 0.0, "Male": 1.0}
yes_no_options = {"No": 0.0, "Yes": 1.0}
chest_pain_options = {
    "Typical angina": 1.0,
    "Atypical angina": 2.0,
    "Non-anginal pain": 3.0,
    "Asymptomatic": 4.0,
}
ecg_options = {
    "Normal": 0.0,
    "ST-T wave abnormality": 1.0,
    "Left ventricular hypertrophy": 2.0,
}
slope_options = {
    "Upsloping": 1.0,
    "Flat": 2.0,
    "Downsloping": 3.0,
}
thal_options = {
    "Normal": 3.0,
    "Fixed defect": 6.0,
    "Reversible defect": 7.0,
}
ca_options = {
    "0 vessels": 0.0,
    "1 vessel": 1.0,
    "2 vessels": 2.0,
    "3 vessels": 3.0,
}


def default_label(options, raw_value):
    for label, value in options.items():
        if float(raw_value) == float(value):
            return label
    return next(iter(options))


def select_with_default(label, options, raw_value, help_text):
    labels = list(options)
    default = default_label(options, raw_value)
    choice = st.selectbox(label, labels, index=labels.index(default), help=help_text)
    return options[choice]

left, right = st.columns([1.35, 1], gap="large")

with left:
    st.subheader("Patient Inputs")
    st.markdown("<p class='hint'>The form is pre-filled with one real test patient.</p>", unsafe_allow_html=True)

    with st.form("patient_form"):
        st.markdown("**Basic information**")
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.slider("Age", 20, 80, int(sample.get("age", 55)), help="Patient age in years")
        with c2:
            sex = select_with_default("Sex", sex_options, sample.get("sex", 1), "Patient biological sex")
        with c3:
            fbs = select_with_default(
                "Fasting blood sugar > 120 mg/dl",
                yes_no_options,
                sample.get("fbs", 0),
                "Whether fasting blood sugar is above 120 mg/dl",
            )

        st.markdown("**Symptoms and test results**")
        c1, c2, c3 = st.columns(3)
        with c1:
            cp = select_with_default(
                "Chest pain type",
                chest_pain_options,
                sample.get("cp", 4),
                "UCI Cleveland coding: 1 typical, 2 atypical, 3 non-anginal, 4 asymptomatic",
            )
        with c2:
            exang = select_with_default(
                "Exercise-induced angina",
                yes_no_options,
                sample.get("exang", 0),
                "Whether exercise causes angina",
            )
        with c3:
            restecg = select_with_default(
                "Resting ECG",
                ecg_options,
                sample.get("restecg", 0),
                "Resting electrocardiographic result",
            )

        c1, c2, c3 = st.columns(3)
        with c1:
            trestbps = st.number_input(
                "Resting blood pressure",
                min_value=80,
                max_value=220,
                value=int(sample.get("trestbps", 130)),
                step=1,
                help="mmHg on admission",
            )
        with c2:
            chol = st.number_input(
                "Serum cholesterol",
                min_value=100,
                max_value=650,
                value=int(sample.get("chol", 240)),
                step=1,
                help="mg/dl",
            )
        with c3:
            thalach = st.number_input(
                "Maximum heart rate",
                min_value=60,
                max_value=220,
                value=int(sample.get("thalach", 150)),
                step=1,
                help="Maximum heart rate achieved",
            )

        st.markdown("**Exercise ECG details**")
        c1, c2, c3 = st.columns(3)
        with c1:
            oldpeak = st.slider(
                "ST depression (oldpeak)",
                0.0,
                7.0,
                float(sample.get("oldpeak", 1.0)),
                step=0.1,
                help="ST depression induced by exercise relative to rest",
            )
        with c2:
            slope = select_with_default(
                "ST slope",
                slope_options,
                sample.get("slope", 2),
                "Slope of the peak exercise ST segment",
            )
        with c3:
            ca = select_with_default(
                "Major vessels coloured",
                ca_options,
                sample.get("ca", 0),
                "Number of major vessels coloured by fluoroscopy",
            )

        thal = select_with_default(
            "Thalassemia result",
            thal_options,
            sample.get("thal", 3),
            "UCI Cleveland coding: 3 normal, 6 fixed defect, 7 reversible defect",
        )

        submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

    values = {
        "cp": cp,
        "restecg": restecg,
        "slope": slope,
        "thal": thal,
        "age": float(age),
        "trestbps": float(trestbps),
        "chol": float(chol),
        "thalach": float(thalach),
        "oldpeak": float(oldpeak),
        "ca": ca,
        "sex": sex,
        "fbs": fbs,
        "exang": exang,
    }

with right:
    st.subheader("Prediction Result")
    if submitted:
        raw = pd.DataFrame([values])
        pred = int(pipeline.predict(raw)[0])
        proba = pipeline.predict_proba(raw)[0]
        confidence = float(np.max(proba))
        disease_probability = float(proba[1])

        label = "Disease Present" if pred else "No Disease"
        css_class = "risk-bad" if pred else "risk-ok"
        st.markdown(f"<h2 class='{css_class}'>{label}</h2>", unsafe_allow_html=True)

        a, b = st.columns(2)
        a.metric("Confidence", f"{confidence * 100:.1f}%")
        b.metric("Disease probability", f"{disease_probability * 100:.1f}%")

        model = pipeline.named_steps["model"]
        importances = model.feature_importances_
        top_idx = np.argsort(importances)[-3:][::-1]
        top_features = [feature_names[i] for i in top_idx]
        top_values = importances[top_idx]

        fig, ax = plt.subplots(figsize=(6, 2.7))
        ax.barh(top_features[::-1], top_values[::-1], color="#3264a8")
        ax.set_xlabel("Importance")
        ax.set_title("Top 3 Feature Drivers")
        ax.grid(axis="x", alpha=0.25)
        st.pyplot(fig, use_container_width=True)

        if pred:
            st.write(
                "This patient is flagged as higher risk. The result should be reviewed "
                "with symptoms, ECG or stress-test findings, and clinical judgement."
            )
        else:
            st.write(
                "This patient is estimated as lower risk by the model. Continue routine "
                "clinical judgement, especially if symptoms or risk factors are present."
            )
    else:
        st.info("The form is pre-filled with a real test patient. Press Predict to generate the result.")
