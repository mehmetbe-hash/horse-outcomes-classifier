import io
import urllib.request
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Horse Health Outcomes", layout="wide")
st.title("Predict Health Outcomes of Horses (S3E22)")
st.caption("Soft VotingClassifier pipeline with lesion feature engineering and probability adjustment.")

MODEL_PATH = Path("horse_voting_model.joblib")
RELEASE_ZIP_URL = (
    "https://github.com/mehmetbe-hash/horse-outcomes-classifier/"
    "releases/download/v1.0.0/horse_voting_model.zip"
)


def ensure_model_file() -> Path:
    if MODEL_PATH.exists():
        return MODEL_PATH

    req = urllib.request.Request(
        RELEASE_ZIP_URL,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        zip_bytes = resp.read()

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        zf.extractall(".")

    if not MODEL_PATH.exists():
        joblib_files = list(Path(".").rglob("*.joblib"))
        candidates = [
            p
            for p in joblib_files
            if p.name not in {"horse_label_encoder.joblib", "horse_classes.joblib"}
        ]
        if candidates:
            candidates[0].replace(MODEL_PATH)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "horse_voting_model.joblib could not be found after extracting horse_voting_model.zip."
        )

    return MODEL_PATH


@st.cache_resource
def load_artifacts():
    model_file = ensure_model_file()
    model = joblib.load(model_file)
    encoder = joblib.load("horse_label_encoder.joblib")
    classes = joblib.load("horse_classes.joblib")
    return model, encoder, classes


model, encoder, classes = load_artifacts()


def build_features(df_raw):
    df = df_raw.copy()
    if "id" in df.columns:
        df = df.drop(columns=["id"])
    if "hospital_number" in df.columns:
        df = df.drop(columns=["hospital_number"])

    lesion_source = (
        df["lesion_1"]
        if "lesion_1" in df.columns
        else pd.Series([0] * len(df), index=df.index)
    )
    lesion_str = lesion_source.fillna(0).astype(int).astype(str).str.zfill(5)

    df["lesion_site"] = lesion_str.str.slice(0, 2).astype(int)
    df["lesion_type"] = lesion_str.str.slice(2, 3).astype(int)
    df["lesion_subtype"] = lesion_str.str.slice(3, 4).astype(int)
    df["lesion_code"] = lesion_str.str.slice(4, 5).astype(int)

    lesion_2 = (
        df["lesion_2"]
        if "lesion_2" in df.columns
        else pd.Series([0] * len(df), index=df.index)
    )
    lesion_3 = (
        df["lesion_3"]
        if "lesion_3" in df.columns
        else pd.Series([0] * len(df), index=df.index)
    )
    df["has_lesion_2"] = (lesion_2.fillna(0) > 0).astype(int)
    df["has_lesion_3"] = (lesion_3.fillna(0) > 0).astype(int)
    return df


euth_multiplier = st.slider("euthanized probability multiplier", 0.5, 1.5, 0.9, 0.05)

uploaded_file = st.file_uploader("Upload test CSV (e.g. test.csv)", type=["csv"])

if uploaded_file is not None:
    raw_df = pd.read_csv(uploaded_file)
    st.write("Uploaded shape:", raw_df.shape)
    st.dataframe(raw_df.head(5))

    expected_cols = (
        list(model.feature_names_in_)
        if hasattr(model, "feature_names_in_")
        else None
    )
    fe_df = build_features(raw_df)

    if expected_cols is not None:
        for col in expected_cols:
            if col not in fe_df.columns:
                fe_df[col] = np.nan
        fe_df = fe_df[expected_cols]

    proba = model.predict_proba(fe_df)
    class_list = list(encoder.classes_)
    adj_proba = proba.copy()
    if "euthanized" in class_list:
        euth_idx = class_list.index("euthanized")
        adj_proba[:, euth_idx] = adj_proba[:, euth_idx] * euth_multiplier

    preds_encoded = np.argmax(adj_proba, axis=1)
    preds_label = encoder.inverse_transform(preds_encoded)

    out_df = pd.DataFrame()
    out_df["id"] = (
        raw_df["id"] if "id" in raw_df.columns else np.arange(len(raw_df))
    )
    out_df["outcome"] = preds_label

    st.subheader("Predictions Preview")
    st.dataframe(out_df.head(10))
    st.bar_chart(out_df["outcome"].value_counts())

    csv_bytes = out_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download submission.csv",
        data=csv_bytes,
        file_name="submission.csv",
        mime="text/csv",
    )
else:
    st.info(
        "Upload a test CSV file to run batch predictions, or check the saved submission.csv in your repo."
    )
    st.write("Saved classes:", classes)
