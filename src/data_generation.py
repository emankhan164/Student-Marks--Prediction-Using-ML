"""Generate a reproducible synthetic dataset for the Student Marks Prediction project."""
from pathlib import Path
import numpy as np
import pandas as pd

def generate_dataset(n_samples=1000, random_state=42):
    rng = np.random.default_rng(random_state)
    study_hours = rng.uniform(0.5, 10.0, n_samples)
    # A simple illustrative relationship with noise; marks are clipped to 0–100.
    marks = 8.0 + 8.8 * study_hours + rng.normal(0, 8, n_samples)
    marks = np.clip(marks, 0, 100)
    return pd.DataFrame({
        "Study_Hours_Per_Day": np.round(study_hours, 2),
        "Marks": np.round(marks, 1)
    })

if __name__ == "__main__":
    output = Path(__file__).resolve().parents[1] / "data" / "student_marks.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    generate_dataset().to_csv(output, index=False)
    print(f"Dataset saved to: {output}")
