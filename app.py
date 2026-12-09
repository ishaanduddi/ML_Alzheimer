# app.py
# Streamlit demonstration of the trained pipeline. Enter a recording UID; the app
# preprocesses the audio, extracts the features, loads a model from the model
# registry and shows the predicted class (CONTROL / MCI / ADRD), the class
# probabilities, the preprocessing figure and SHAP / LIME explanations.
# Run from the repository root with:  streamlit run app.py
# It uses the 3-class models in "3-class Classification/" and the dataset in 2_alzheimer_s_Dementia/.
# Academic research prototype - NOT a clinical diagnostic tool.

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent
# The 3-class pipeline (src/, models/, results/) lives in its own folder; the dataset is shared at the root.
PROJECT_ROOT = REPO_ROOT / "3-class Classification"
DATASET_DIR = REPO_ROOT / "2_alzheimer_s_Dementia"
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from audio_preprocessing import plot_preprocessing_stages, preprocess_audio  # noqa: E402
from explainability import (build_lime_explainer, compute_shap_values, explain_with_lime,  # noqa: E402
                            plot_shap_waterfall)
from feature_extraction import extract_features_from_audio  # noqa: E402
from training import load_model_artifacts, predict_single_recording  # noqa: E402
from utils import CLASS_NAMES, ProjectPaths, find_audio_file, load_json  # noqa: E402

paths = ProjectPaths(PROJECT_ROOT, dataset_dir=DATASET_DIR)

DISCLAIMER = ("**Academic research prototype.** This application demonstrates a student machine-learning "
              "project. It is **not** a clinical diagnostic tool and must not be used to make any medical "
              "decision.")


@st.cache_resource
def load_registry():
    return load_json(paths.model_registry_json)


@st.cache_resource
def load_artifacts(model_path):
    return load_model_artifacts(PROJECT_ROOT / model_path)


@st.cache_data
def load_demographics():
    """Only age and gender (model inputs) are read from the metadata - never the diagnosis."""
    metadata = pd.read_csv(paths.metadata_csv, usecols=["uid", "age", "gender"], dtype={"uid": str})
    return metadata.set_index("uid")


def demographic_features(uid):
    table = load_demographics()
    if uid not in table.index:
        return {"demo_age": np.nan, "demo_gender_female": np.nan}
    gender = str(table.loc[uid, "gender"]).strip().lower()
    return {"demo_age": float(table.loc[uid, "age"]),
            "demo_gender_female": 1.0 if gender == "female" else 0.0 if gender == "male" else np.nan}


def model_label(entry):
    roles = ", ".join(entry["roles"])
    return f"{entry['feature_extraction_method']} + {entry['model_name']}  [{roles}]"


def show_explanations(artifacts, utterance_features, demographics, uid):
    info = artifacts["info"]
    feature_names = info["feature_columns"]
    values = {**utterance_features, **demographics}
    x = np.array([[values.get(c, np.nan) for c in feature_names]], dtype=float)
    training_data = artifacts["training_data"]
    medians = np.nanmedian(training_data, axis=0)
    x = np.where(np.isfinite(x), x, medians)
    pipeline = artifacts["pipeline"]
    predicted = int(pipeline.predict_proba(x)[0].argmax())

    st.subheader("SHAP explanation")
    with st.spinner("Computing SHAP values..."):
        shap_values, base_values, explainer_name = compute_shap_values(pipeline, info["model_name"], training_data, x)
        output = paths.explainability_dir / f"app_shap_{uid}.png"
        plot_shap_waterfall(shap_values[0, :, predicted], base_values[0, predicted], x[0], feature_names,
                            f"SHAP - contribution towards {CLASS_NAMES[predicted]}", output)
    st.caption(f"{explainer_name}. Red bars push towards {CLASS_NAMES[predicted]}, blue bars push away.")
    st.image(str(output))
    output.unlink(missing_ok=True)

    st.subheader("LIME explanation")
    with st.spinner("Computing LIME explanation..."):
        explainer = build_lime_explainer(training_data, feature_names)
        weights, fig = explain_with_lime(explainer, pipeline.predict_proba, x[0], predicted)
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(pd.DataFrame(weights, columns=["rule", "weight (+ supports / - opposes)"]))


def main():
    st.set_page_config(page_title="Speech-based cognitive classification (academic prototype)", layout="wide")
    st.title("Speech-based CONTROL / MCI / ADRD classification")
    st.warning(DISCLAIMER)

    registry = load_registry()
    if registry is None:
        st.error("No model registry found (models/model_registry.json). Run main.ipynb up to Section 12 first.")
        return
    if not paths.metadata_csv.exists():
        st.error(f"Dataset not found at {paths.dataset_dir}.")
        return

    entries = registry["models"]
    default_index = next((i for i, e in enumerate(entries) if e.get("is_overall_best")), 0)
    selected_index = st.sidebar.selectbox("Model", range(len(entries)), index=default_index,
                                          format_func=lambda i: model_label(entries[i]))
    entry = entries[selected_index]
    st.sidebar.write(f"Validation Macro-F1: {entry['validation_macro_f1']:.3f}")
    explainable = [e for e in entries if "explainability_model" in e["roles"]]

    uid = st.text_input("Recording UID (e.g. the 4-letter name of an audio file)").strip()
    if not st.button("Analyse recording") or not uid:
        return

    audio_path = find_audio_file(paths, uid)
    if audio_path is None:
        st.error(f"UID '{uid}' was not found in the train_audios or test_audios folders.")
        return

    st.audio(str(audio_path))
    with st.spinner("Preprocessing audio and extracting features..."):
        try:
            preprocessed = preprocess_audio(audio_path)
            utterance_features, mfcc_sequence, plp_sequence = extract_features_from_audio(
                audio_path, preprocessed=preprocessed)
        except Exception as error:
            st.error(f"Could not process this recording: {error}")
            return
    demographics = demographic_features(uid)

    artifacts = load_artifacts(entry["model_path"])
    probabilities = predict_single_recording(artifacts, utterance_features,
                                             {"mfcc": mfcc_sequence, "plp": plp_sequence}, demographics)
    predicted = CLASS_NAMES[int(np.argmax(probabilities))]

    left, right = st.columns([1, 2])
    with left:
        st.subheader("Model output")
        st.metric("Predicted class", predicted)
        st.bar_chart(pd.DataFrame({"probability": probabilities}, index=CLASS_NAMES))
        st.caption(f"Model: {entry['feature_extraction_method']} + {entry['model_name']}")
    with right:
        st.subheader("Preprocessing")
        fig = plot_preprocessing_stages(audio_path, uid, result=preprocessed)
        st.pyplot(fig)
        plt.close(fig)

    if explainable:
        explain_entry = explainable[0]
        st.divider()
        st.write(f"Explanations use the best classical model: "
                 f"**{explain_entry['feature_extraction_method']} + {explain_entry['model_name']}** "
                 "(SHAP/LIME need named, fixed-length features).")
        try:
            show_explanations(load_artifacts(explain_entry["model_path"]), utterance_features, demographics, uid)
        except Exception as error:
            st.info(f"Explanation not available: {error}")
    else:
        st.info("No explainability model in the registry - SHAP/LIME explanations are not available.")


if __name__ == "__main__":
    main()
