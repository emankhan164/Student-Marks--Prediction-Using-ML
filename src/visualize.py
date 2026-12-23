"""Create charts for the student marks dataset and model results."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "student_marks.csv"
FIGURES = ROOT / "reports" / "figures"

def main():
    data = pd.read_csv(DATA)
    FIGURES.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.scatter(data["Study_Hours_Per_Day"], data["Marks"], alpha=0.55)
    plt.xlabel("Study Hours Per Day")
    plt.ylabel("Examination Marks")
    plt.title("Study Hours vs Examination Marks")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURES / "study_hours_vs_marks.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.hist(data["Marks"], bins=20, edgecolor="black")
    plt.xlabel("Examination Marks")
    plt.ylabel("Number of Students")
    plt.title("Distribution of Student Marks")
    plt.tight_layout()
    plt.savefig(FIGURES / "marks_distribution.png", dpi=160)
    plt.close()
    print(f"Charts saved in: {FIGURES}")

if __name__ == "__main__":
    main()
