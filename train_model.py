"""Train, compare, evaluate, and save a customer churn model."""
from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "customer_churn_data.csv"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
TARGET = "Churn"
FEATURES = ["Age", "Gender", "Tenure", "MonthlyCharges", "ContractType",
            "InternetService", "TotalCharges", "TechSupport"]

def load_data():
    df = pd.read_csv(DATA)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    df = df.drop_duplicates().copy()
    df[TARGET] = df[TARGET].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
    if df[TARGET].isna().any():
        raise ValueError("Churn must contain only Yes or No values.")
    return df

def make_pipeline(model):
    numeric = ["Age", "Tenure", "MonthlyCharges", "TotalCharges"]
    categorical = [c for c in FEATURES if c not in numeric]
    prep = ColumnTransformer([
        ("numbers", Pipeline([("fill", SimpleImputer(strategy="median")),
                               ("scale", StandardScaler())]), numeric),
        ("categories", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                                  ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    return Pipeline([("prepare", prep), ("model", model)])

def main():
    ARTIFACTS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    df = load_data()
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=350, min_samples_leaf=3,
                                                   class_weight="balanced", random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows, trained = [], {}
    for name, estimator in candidates.items():
        pipeline = make_pipeline(estimator)
        score = cross_validate(pipeline, X_train, y_train, cv=cv,
                               scoring={"f1": "f1", "roc_auc": "roc_auc", "accuracy": "accuracy"})
        rows.append({"Model": name, "CV F1": score["test_f1"].mean(),
                     "CV ROC-AUC": score["test_roc_auc"].mean(),
                     "CV Accuracy": score["test_accuracy"].mean()})
        trained[name] = pipeline
    comparison = pd.DataFrame(rows).sort_values(["CV F1", "CV ROC-AUC"], ascending=False)
    comparison.to_csv(REPORTS / "model_comparison.csv", index=False)
    best_name = comparison.iloc[0]["Model"]
    best = trained[best_name].fit(X_train, y_train)
    predictions = best.predict(X_test)
    probabilities = best.predict_proba(X_test)[:, 1]
    metrics = {
        "best_model": best_name, "test_rows": int(len(X_test)),
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
    }
    joblib.dump(best, ARTIFACTS / "churn_model.joblib")
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (REPORTS / "classification_report.txt").write_text(
        classification_report(y_test, predictions, target_names=["Stay", "Churn"]), encoding="utf-8")
    plt.figure(figsize=(5, 4))
    sns.heatmap(confusion_matrix(y_test, predictions), annot=True, fmt="d", cmap="Blues",
                xticklabels=["Stay", "Churn"], yticklabels=["Stay", "Churn"])
    plt.title(f"Confusion Matrix — {best_name}")
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.tight_layout()
    plt.savefig(REPORTS / "confusion_matrix.png", dpi=160); plt.close()
    print("Training complete.")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
