# Predict Health Outcomes of Horses (Kaggle S3E22)

End-to-end tabular classification pipeline for predicting horse health outcomes (`lived`, `died`, `euthanized`) using `pandas`, `scikit-learn`, and `Streamlit`.

## Highlights
- Removed `hospital_number` ID noise.
- Engineered `lesion_1` components (`lesion_site`, `lesion_type`, `lesion_subtype`, `lesion_code`) and presence flags (`has_lesion_2`, `has_lesion_3`).
- Built a leakage-free `ColumnTransformer` (`SimpleImputer` + `OneHotEncoder`) inside a soft `VotingClassifier` (`RandomForest`, `HistGradientBoosting`, `ExtraTrees`).
- Best 5-Fold CV Micro-F1: **0.7182**; OOF Micro-F1 with `euthanized` probability multiplier (`0.9`): **0.7198**.
- Verified `submission.csv`: **824 rows**, `id` range `1235–2058`, **0 missing values**.

## Live Demo & Artifacts
- **Streamlit App:** https://horse-outcomes-s3e22.streamlit.app/
- **Model Release (`v1.0.0`):** https://github.com/mehmetbe-hash/horse-outcomes-classifier/releases/tag/v1.0.0 (`horse_voting_model.zip`)

## Saved Artifacts
- `horse_voting_model.joblib`
- `horse_label_encoder.joblib`
- `horse_classes.joblib`
- `submission.csv`

## Run Locally / Streamlit
pip install -r requirements.txt
streamlit run app.py
