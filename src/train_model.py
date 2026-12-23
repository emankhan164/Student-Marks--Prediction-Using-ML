"""Train and compare linear regression algorithms for predicting marks from study hours."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "student_marks.csv"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "reports" / "results"

def main():
    if not DATA_PATH.exists():
        from data_generation import generate_dataset
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        generate_dataset().to_csv(DATA_PATH, index=False)

    data = pd.read_csv(DATA_PATH)
    X = data[["Study_Hours_Per_Day"]]
    y = data["Marks"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    models = {
        "Linear Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression())
        ]),
        "Ridge Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0))
        ]),
        "Lasso Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Lasso(alpha=0.1, max_iter=10000))
        ])
    }

    rows = []
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        rmse = mean_squared_error(y_test, predictions) ** 0.5
        rows.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, predictions),
            "RMSE": rmse,
            "R2": r2_score(y_test, predictions)
        })
        fitted[name] = model

    results = pd.DataFrame(rows).sort_values("RMSE")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    best_name = results.iloc[0]["Model"]
    joblib.dump(fitted[best_name], MODEL_DIR / "best_model.joblib")
    with open(MODEL_DIR / "model_info.json", "w", encoding="utf-8") as f:
        json.dump({"best_model": best_name}, f, indent=2)

    print("\\nLinear-model comparison:")
    print(results.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\\nBest model saved: {best_name}")

if __name__ == "__main__":
    main()
