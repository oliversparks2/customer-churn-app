from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).parents[1]

def test_saved_model_makes_probability():
    model = joblib.load(ROOT / "artifacts" / "churn_model.joblib")
    customer = pd.DataFrame([{"Age": 34, "Gender": "Female", "Tenure": 7,
        "MonthlyCharges": 75.0, "ContractType": "Month-to-month",
        "InternetService": "Fiber optic", "TotalCharges": 525.0, "TechSupport": "No"}])
    probability = model.predict_proba(customer)[0, 1]
    assert 0 <= probability <= 1
