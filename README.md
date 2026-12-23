# Student Marks Prediction Based on Study Hours Using Machine Learning

## Project overview
This beginner-friendly supervised machine learning project estimates examination marks from the average number of study hours per day. It compares three linear regression algorithms—Linear Regression, Ridge Regression, and Lasso Regression—then provides a Streamlit interface for interactive predictions.

## Dataset
The project generates 1,000 **synthetic** student records with two columns:
- `Study_Hours_Per_Day`: average daily study time
- `Marks`: illustrative examination marks from 0 to 100

The generated data is not collected from real students. Its pattern is deliberately simple for learning and demonstration.

## Requirements
Python 3.9 or newer is recommended.

## Run the project
Open a terminal in the project folder and run:

```bash
pip install -r requirements.txt
python main.py
streamlit run app.py
```

The first command installs libraries. `python main.py` generates the dataset, trains and compares models, saves the best model, and creates charts. The last command launches the interactive application in a browser.

## Evaluation
The project compares Linear Regression, Ridge Regression, and Lasso Regression, and reports MAE, RMSE, and R² on a held-out test set. Lower MAE/RMSE and higher R² generally indicate better test performance. Actual scores are produced when the code is run; they are not pre-filled in this proposal.

## Important limitation
The dataset is synthetic and the relationship is built into the data-generation script. Results demonstrate the workflow only and should not be interpreted as proof that study hours alone determine real students' marks. Real academic outcomes depend on many factors.

## Folder structure
- `data/`: generated CSV dataset
- `src/`: dataset generation, training, and visualization scripts
- `models/`: saved trained model
- `reports/`: charts and evaluation results
- `app.py`: Streamlit prediction interface
- `main.py`: runs the complete preparation workflow
