import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Student Placement Prediction System", page_icon="🎓", layout="centered")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "placement_model.pkl"
META_PATH = BASE_DIR / "model_metadata.pkl"

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    metadata = joblib.load(META_PATH)
    return model, metadata

st.title("🎓 Student Placement Prediction System")
st.caption("Machine Learning based placement category demonstration")

if not MODEL_PATH.exists() or not META_PATH.exists():
    st.error("Required model files are missing. Keep placement_model.pkl and model_metadata.pkl in the same folder as app.py.")
    st.stop()

try:
    model, metadata = load_artifacts()
except Exception as exc:
    st.error(f"Could not load the saved model files: {exc}")
    st.stop()

st.info(
    "Educational demonstration only. The model was recreated using synthetic data. "
    "Its predictions are not real employment probabilities and must not be used for "
    "actual recruitment or university placement decisions."
)

st.subheader("Enter Student Details")
with st.form("placement_form"):
    col1, col2 = st.columns(2)
    with col1:
        cgpa = st.number_input("CGPA", min_value=0.0, max_value=10.0, value=7.5, step=0.1)
        branch = st.selectbox("Branch", metadata["branch_options"])
        internships = st.number_input("Number of Internships", min_value=0, max_value=10, value=1, step=1)
        projects = st.number_input("Number of Projects", min_value=0, max_value=20, value=2, step=1)
        aptitude = st.slider("Aptitude Score", 0, 100, 70)
        attendance = st.slider("Attendance (%)", 0, 100, 85)
    with col2:
        technical = st.slider("Technical Skills (1-10)", 1, 10, 7)
        communication = st.slider("Communication Skills (1-10)", 1, 10, 7)
        soft = st.slider("Soft Skills (1-10)", 1, 10, 7)
        backlogs = st.number_input("Number of Backlogs", min_value=0, max_value=20, value=0, step=1)
        certifications = st.number_input("Number of Certifications", min_value=0, max_value=20, value=2, step=1)

    submitted = st.form_submit_button("Predict Placement Category", use_container_width=True)

if submitted:
    input_data = pd.DataFrame([{
        "CGPA": cgpa,
        "Branch": branch,
        "Internships": internships,
        "Projects": projects,
        "Aptitude Score": aptitude,
        "Technical Skills": technical,
        "Communication Skills": communication,
        "Soft Skills": soft,
        "Backlogs": backlogs,
        "Certifications": certifications,
        "Attendance": attendance
    }])

    prediction = model.predict(input_data)[0]
    st.subheader("Prediction Result")
    if prediction == "Placed":
        st.success("Predicted Category: Placed")
    else:
        st.warning("Predicted Category: Not Placed")

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_data)[0]
        class_probabilities = dict(zip(model.classes_, probabilities))
        st.write("Model output scores (based on synthetic training data):")
        st.progress(float(class_probabilities.get("Placed", 0.0)))
        st.write(f"Placed: {class_probabilities.get('Placed', 0.0) * 100:.1f}%")
        st.write(f"Not Placed: {class_probabilities.get('Not Placed', 0.0) * 100:.1f}%")

    st.caption("These scores are illustrative model outputs, not verified personal placement chances.")
