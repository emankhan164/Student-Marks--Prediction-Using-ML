"""Streamlit interface for the Student Marks Prediction project."""
from pathlib import Path
import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"

st.set_page_config(page_title="Student Marks Predictor", page_icon="🎓", layout="centered")
st.title("🎓 Student Marks Predictor")
st.write("Estimate examination marks using daily study hours and a trained machine learning model.")
st.info("This is an educational demonstration using synthetic data. Predictions are estimates, not guarantees.")

if not MODEL_PATH.exists():
    st.warning("The trained model has not been created yet. Run the setup commands in README.md first.")
    st.stop()

model = joblib.load(MODEL_PATH)
hours = st.number_input("Average study hours per day", min_value=0.0, max_value=24.0,
                        value=3.0, step=0.5)
if st.button("Predict Marks", type="primary"):
    prediction = float(model.predict([[hours]])[0])
    prediction = max(0.0, min(100.0, prediction))
    st.metric("Estimated examination marks", f"{prediction:.1f} / 100")
    st.caption("The result is based on patterns learned from the project's generated sample dataset.")
