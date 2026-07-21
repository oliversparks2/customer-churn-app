# Customer Churn Predictor

A friendly Streamlit app that estimates whether a customer is likely to leave.

## Run it

1. Open this folder in VS Code.
2. Create and activate a virtual environment.
3. Install packages: `pip install -r requirements.txt`
4. Put your real CSV at `data/customer_churn_data.csv` (same headers as the included demo file).
5. Train the model: `python train_model.py`
6. Start the app: `streamlit run app.py`

## What the files do

- `train_model.py` cleans the data, compares several models with cross-validation, saves the best one, and creates evaluation reports.
- `app.py` is the web app for a user to enter a customer's details.
- `tests/test_pipeline.py` checks that the saved model can make a valid prediction.
- `artifacts/` is created after training and contains the model and metrics.
- `reports/` is created after training and contains a confusion-matrix picture and a model-comparison table.

## Important

The included CSV is **demo data**, generated only because the original uploaded attachment was unavailable in this workspace. Replace it with the real dataset and run `python train_model.py` before using results for any decision.

Expected columns: `CustomerID`, `Age`, `Gender`, `Tenure`, `MonthlyCharges`, `ContractType`, `InternetService`, `TotalCharges`, `TechSupport`, `Churn`.
