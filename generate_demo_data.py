"""Create a clearly labelled synthetic dataset so the project is runnable without the original attachment."""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 1000
tenure = rng.integers(0, 73, n)
monthly = np.round(rng.uniform(20, 125, n), 2)
contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[.55, .25, .20])
support = rng.choice(["Yes", "No"], n, p=[.45, .55])
internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[.35, .5, .15])
logit = -0.4 + 1.1*(contract=="Month-to-month") + .55*(support=="No") + .5*(internet=="Fiber optic") - .035*tenure + .012*(monthly-70)
p = 1/(1+np.exp(-logit))
df = pd.DataFrame({"CustomerID": [f"DEMO-{i:04d}" for i in range(1,n+1)], "Age": rng.integers(18, 80, n),
 "Gender": rng.choice(["Female","Male"], n), "Tenure": tenure, "MonthlyCharges": monthly,
 "ContractType": contract, "InternetService": internet, "TotalCharges": np.round(monthly*(tenure+rng.uniform(.2,1,n)),2),
 "TechSupport": support, "Churn": np.where(rng.random(n)<p,"Yes","No")})
out = Path(__file__).parent / "data"; out.mkdir(exist_ok=True)
df.to_csv(out / "customer_churn_data.csv", index=False)
print("Created demo data. Replace this file with the real attachment when available.")
