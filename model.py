"""
model.py

- Loads cleaned data
- Builds multiple models (Logistic Regression, Random Forest, XGBoost)
- Performs hyperparameter tuning
- Evaluates with precision, recall, F1, ROC-AUC
- Saves the best model
"""

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
)

def evaluate_model(y_true, y_pred, y_proba, model_name):
    """Return model performance metrics."""
    metrics = {
        'Model': model_name,
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred),
        'Recall': recall_score(y_true, y_pred),
        'F1-score': f1_score(y_true, y_pred),
        'ROC-AUC': roc_auc_score(y_true, y_proba)
    }
    return metrics

def train_models(data_path: str):
    """Train, tune, and evaluate multiple models."""
    df = pd.read_csv(data_path)
    print(f"✅ Loaded cleaned data. Shape: {df.shape}")

    X = df.drop('Churn', axis=1)
    y = df['Churn']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Define models and pipelines
    models = {
        "LogisticRegression": Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(max_iter=1000, solver='liblinear'))
        ]),
        "RandomForest": Pipeline([
            ('clf', RandomForestClassifier(random_state=42))
        ]),
        "XGBoost": Pipeline([
            ('clf', XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42))
        ])
    }

    # Hyperparameter grids
    param_grids = {
        "LogisticRegression": {'clf__C': [0.1, 1, 10]},
        "RandomForest": {'clf__n_estimators': [100, 200], 'clf__max_depth': [5, 10, None]},
        "XGBoost": {'clf__n_estimators': [100, 200], 'clf__max_depth': [3, 5, 7]}
    }

    results = []

    for name, pipeline in models.items():
        print(f"\n🚀 Training {name}...")
        grid = GridSearchCV(
            pipeline, param_grids[name], cv=5, scoring='recall', n_jobs=-1, verbose=0
        )
        grid.fit(X_train, y_train)

        best_model = grid.best_estimator_
        y_pred = best_model.predict(X_test)
        y_proba = best_model.predict_proba(X_test)[:, 1]

        metrics = evaluate_model(y_test, y_pred, y_proba, name)
        metrics['BestParams'] = grid.best_params_
        results.append(metrics)

        print(f"{name} — Recall: {metrics['Recall']:.3f}, ROC-AUC: {metrics['ROC-AUC']:.3f}")

        # Save best model
        joblib.dump(best_model, f"outputs/{name}_best.pkl")

    # Compare models
    results_df = pd.DataFrame(results)
    results_df.to_csv("outputs/model_comparison.csv", index=False)

    best_model_name = results_df.sort_values("ROC-AUC", ascending=False).iloc[0]['Model']
    print(f"\n🏆 Best Model: {best_model_name}")

    return results_df


if __name__ == "__main__":
    results_df = train_models("outputs/cleaned_telco.csv")
    print(results_df)
